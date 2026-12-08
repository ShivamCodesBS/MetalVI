//! `XH_GPU_RT=metal`: the title's `CS_CollisionRaytraced` (caf96a3229145fa6) as a hand-written
//! Metal kernel on the host's own ray structures (`rt_accel`). The kernel is `rt_collision.metal`;
//! what it was written from is `analysis/decoded/work-rt/caf96a32-part1.md` and `-part2.md`. This
//! file finds the title's resources for it (the two tables of the program's root signature by the
//! offsets the program itself loads them from, its root constant, and the view heap the program
//! picks a material's mesh buffers and alpha texture from) and dispatches it in the title's place.
//!
//! The program moves the particles of one emitter (root constant 0) from their previous position
//! (t389) to their current one (u31) along a ray against the scene (t383); a particle that hits a
//! triangle is put back onto the hit plane, its direction reflected about the interpolated vertex
//! normal (fetched through the heap), its speed scaled, possibly brought to rest and possibly
//! killed (the emitter's count u32 counts it down).

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceUsage, MTLTexture,
};

use super::draw::table;
use super::exec::Run;
use super::heaps;
use super::record::{DrawCall, RootArgument};
use super::rt_accel;
use super::rt_common::{buffer, is_depth, is_sint, is_uint, texture};
use super::{Buffer, Host, Texture};

pub(super) const HASH: &str = "caf96a3229145fa6";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_collision.metal")
);

/// The kernel's group: the console's wave of 64 along x (part 1, 1.1: `gid = group * 64 + v0`).
const GROUP: [u32; 3] = [64, 1, 1];

/// Counters the kernel adds to (see the kernel's `stats`).
const STATS: usize = 12;

struct Kernels {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stats: Buffer,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

fn compile(host: &Host) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    // (The program tests the ray for NaN and infinity and keeps NaN in comparisons: IEEE
    // arithmetic, no fast math.)
    opts.setMathMode(MTLMathMode::Safe);
    // (`XH_GPU_RT_FASTMATH=1`: fast math and the text `rt_common::fast_source` makes; off: as here.)
    let (mode, source) = super::rt_common::prepare(SOURCE);
    opts.setMathMode(mode);
    let lib: Retained<ProtocolObject<dyn MTLLibrary>> =
        match host.device.newLibraryWithSource_options_error(
            &NSString::from_str(&super::direct::kernel_source(&source)),
            Some(&opts),
        ) {
            Ok(lib) => lib,
            Err(e) => {
                eprintln!(
                    "[xhost] rt-metal: the collision kernel does not compile: {}",
                    e.localizedDescription()
                );
                return None;
            }
        };
    let func = lib.newFunctionWithName(&NSString::from_str("cs_collision_raytraced"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the collision kernel: {}",
                e.localizedDescription()
            );
            None
        }
    }
}

fn kernels(host: &Host) -> Option<&'static Kernels> {
    static CACHE: OnceLock<Option<Kernels>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let stats = super::Shared(host.device.newBufferWithLength_options(
                STATS * 4,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )?);
            Some(Kernels {
                pipeline: compile(host)?,
                stats,
            })
        })
        .as_ref()
}

/// The kernel's `Args` (`rt_collision.metal`): the root constant, lengths of the buffer views
/// (bytes for the ones the program reads with `s_buffer_load`, elements for its indexed ones),
/// t259's DXGI format, the heap's slot count and t383's instance count.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Args {
    dw0: u32,
    b259: u32,
    f259: u32,
    b260: u32,
    b269: u32,
    n31: u32,
    n389: u32,
    n368: u32,
    b13: u32,
    n369: u32,
    b12: u32,
    n32: u32,
    b0: u32,
    b34: u32,
    nheap: u32,
    nmeta: u32,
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
    SAID.call_once(|| eprintln!("[xhost] rt-metal: collision: t259 is a typed view of DXGI format {f} the kernel has no load for"));
    None
}

/// The bytes of the view at `handle`.
fn bytes(handle: u64) -> u32 {
    heaps::buffer_range(handle).map_or(0, |(_, len)| len.min(u64::from(u32::MAX)) as u32)
}

/// The elements of `size` bytes the view at `handle` holds.
fn count(handle: u64, size: u64) -> u32 {
    heaps::buffer_range(handle).map_or(0, |(_, len)| (len / size).min(u64::from(u32::MAX)) as u32)
}

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    let host = run.host;
    let kernels = kernels(host).ok_or("collision: the kernel is not there")?;
    let root = record.root();
    // T0 = user data 4 = root table 0; T1 = user data 5 = root table 1; b500 = user data 6 =
    // root constants (slot 2); the ResourceHeap = user data 8 (part 1, 1.2; the listing's header).
    let t0 = table(root, 0).ok_or("collision: no root table 0")?;
    let t1 = table(root, 1).ok_or("collision: no root table 1")?;
    let dw0 = match root.0.get(2) {
        Some(RootArgument::Constants(w)) if !w.is_empty() => w[0],
        _ => return Err("collision: no root constants"),
    };
    let heap = record.state.heaps[0];
    let h0 = |dword: u64| t0 + dword * 4;
    let h1 = |dword: u64| t1 + dword * 4;

    let va = rt_accel::tlas_va_from_handle(h1(24)).ok_or("collision: no address of t383")?;
    let t383 = rt_accel::get_tlas(va).ok_or("collision: t383 is not built yet")?;
    let meta = t383
        .instance_meta
        .clone()
        .ok_or("collision: t383 has no instance records")?;

    // The views the program reads with indexed loads of whole dwords: structured views (their
    // strides are the `used` list's); u32 takes a 32-bit atomic add; t259 a format load.
    for (handle, what) in [
        (h1(80), "collision: u31 is not a structured view"),
        (h1(8), "collision: t389 is not a structured view"),
        (h0(288), "collision: t368 is not a structured view"),
        (h1(32), "collision: t369 is not a structured view"),
    ] {
        if view_format(handle) != Some(0) {
            return Err(what);
        }
    }
    if !matches!(view_format(h1(88)), Some(0 | 39 | 41 | 42 | 43)) {
        return Err("collision: u32 is not a buffer of 32-bit words");
    }
    let f259 = typed(h1(16))
        .ok_or("collision: t259 is a typed view of a format the kernel has no load for")?;

    macro_rules! tex {
        ($handle:expr, $what:literal) => {
            texture(run, heap, $handle).ok_or(concat!("collision: no texture ", $what))?
        };
    }
    let t270 = tex!(h1(72), "t270 (curves)");
    let t271 = tex!(h1(64), "t271 (curve layers)");
    let t265 = tex!(h1(56), "t265 (ground)");
    let float = |t: &Texture| {
        let f = t.pixelFormat();
        !(is_uint(f) || is_sint(f) || is_depth(f))
    };
    if ![&t270, &t271, &t265].into_iter().all(float) {
        return Err(
            "collision: a texture the program samples (t270, t271, t265) that is no float color texture",
        );
    }

    macro_rules! buf {
        ($handle:expr, $least:expr, $writes:expr, $what:literal) => {
            buffer(run, $handle, $least, $writes).ok_or(concat!("collision: no buffer ", $what))?
        };
    }
    let b_t259 = buf!(h1(16), 4, false, "t259 (counts)");
    let b_t260 = buf!(h1(40), 12, false, "t260 (bases)");
    let b_t269 = buf!(h1(48), 1420, false, "t269 (emitters)");
    let b_u31 = buf!(h1(80), 96, true, "u31 (particles)");
    let b_t389 = buf!(h1(8), 12, false, "t389 (previous positions)");
    let b_t368 = buf!(h0(288), 116, false, "t368 (materials)");
    let b_t13 = buf!(h0(440), 2048, false, "t13");
    let b_t369 = buf!(h1(32), 64, false, "t369 (normal matrices)");
    let b_t12 = buf!(h0(400), 2044, false, "t12");
    let b_u32 = buf!(h1(88), 4, true, "u32 (emitter counts)");
    let b_b0 = buf!(h1(96), 224, false, "b0");
    let b_b34 = buf!(h1(104), 96, false, "b34 (curve ids)");

    let mut args = Args {
        dw0,
        b259: bytes(h1(16)),
        f259,
        b260: bytes(h1(40)),
        b269: bytes(h1(48)),
        n31: count(h1(80), 96),
        n389: count(h1(8), 12),
        n368: count(h0(288), 116),
        b13: bytes(h0(440)),
        n369: count(h1(32), 64),
        b12: bytes(h0(400)),
        n32: count(h1(88), 4),
        b0: bytes(h1(96)),
        b34: bytes(h1(104)),
        nheap: 0,
        nmeta: t383.instance_count,
    };

    let (encoder, call) = run.native_pass_shared(record)?;
    note_call(&call);
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    // The material records name mesh buffers and an alpha texture by heap index (part 2, 0):
    // the heap's views made current and everything they point at named for this pass.
    let Some(mirror) = run.native_heap(&encoder, record) else {
        run.end_native_pass(0);
        return Err("collision: no view heap");
    };
    args.nheap = mirror.count();
    let bound = Bound {
        tlas: &t383,
        meta: &meta,
        buffers: [
            &b_t259, &b_t260, &b_t269, &b_u31, &b_t389, &b_t368, &b_t13, &b_t369, &b_t12, &b_u32,
            &b_b0, &b_b34,
        ],
        heap: &mirror.buffer,
        textures: [&t270, &t271, &t265],
        args,
    };
    encode(&encoder, kernels, &bound);
    call.dispatch(&encoder, GROUP);
    run.end_native_pass(super::exec::SCOPE_BUFFERS);
    DISPATCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// How the title issued its last dispatch of the program (for the `rt-metal` line).
static LAST_CALL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn note_call(call: &super::draw::NativeCall) {
    use super::draw::NativeCall;
    let text = match call {
        NativeCall::Groups(list, threads) => {
            format!("{:?}{}", list, if *threads { " (threads)" } else { "" })
        }
        NativeCall::Indirect { commands, .. } => {
            format!("indirect, bounded on the GPU: {commands} record(s)")
        }
    };
    *LAST_CALL.lock().unwrap_or_else(|e| e.into_inner()) = text;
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
        "last call {last}; dispatches={} particles={} dropped={} not_finite={} rays={} hits={} non_opaque={} non_opaque_ignored={} alpha_accepted={} responses={} at_rest={} killed={} ground_samples={}",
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
        w[11]
    )
}

/// What the kernel is given, in the order of its arguments.
struct Bound<'a> {
    tlas: &'a rt_accel::RtTlasEntry,
    meta: &'a Buffer,
    /// t259, t260, t269, u31, t389, t368, t13, t369, t12, u32, b0, b34: buffer and offset.
    buffers: [&'a (Buffer, usize); 12],
    /// The view heap's entries (`heaps::Mirror::buffer`).
    heap: &'a Buffer,
    /// t270, t271, t265.
    textures: [&'a Texture; 3],
    args: Args,
}

/// Sets the kernel and everything it reads and writes on `encoder` (the heap's resources are
/// named by `Run::native_heap`).
fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernels: &Kernels,
    bound: &Bound<'_>,
) {
    encoder.setComputePipelineState(&kernels.pipeline);
    // SAFETY: every buffer is bound at an offset inside it; the arguments are copied.
    unsafe {
        encoder.setAccelerationStructure_atBufferIndex(Some(&bound.tlas.accel), 0);
        encoder.setBuffer_offset_atIndex(Some(bound.meta), 0, 1);
        for (index, (b, offset)) in bound.buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(b), *offset, 2 + index);
        }
        encoder.setBuffer_offset_atIndex(Some(bound.heap), 0, 14);
        encoder.setBytes_length_atIndex(NonNull::from(&bound.args).cast(), size_of::<Args>(), 15);
        encoder.setBuffer_offset_atIndex(Some(&kernels.stats), 0, 16);
        for (index, t) in bound.textures.into_iter().enumerate() {
            encoder.setTexture_atIndex(Some(t), index);
        }
    }
    bound.tlas.use_blases(encoder);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::Shared;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{RtBuild, RtGeometrySpec};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLOrigin, MTLPixelFormat,
        MTLRegion, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureDescriptor,
        MTLTextureUsage,
    };

    /// The kernel is Metal: it compiles and makes a pipeline on this machine's GPU.
    #[test]
    fn rt_collision_kernel_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(compile(host).is_some(), "the kernel does not compile");
    }

    fn buf(host: &Host, bytes: usize, set: &[(usize, u32)]) -> (Buffer, usize) {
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

    fn dword(b: &(Buffer, usize), index: usize) -> u32 {
        // SAFETY: inside the buffer.
        unsafe {
            b.0.contents()
                .as_ptr()
                .cast::<u32>()
                .add(index)
                .read_unaligned()
        }
    }

    /// A 2D texture of `w` x `h` texels of `size` bytes each, texel (x, y) = `texel(x, y)`.
    fn tex(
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
        d.setUsage(MTLTextureUsage::ShaderRead);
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

    /// Four halves (an RGBA16Float texel).
    fn h4(v: [u16; 4]) -> Vec<u8> {
        v.iter().flat_map(|h| h.to_le_bytes()).collect()
    }

    /// A triangle geometry from title-like memory: float3 vertices, u32 indices.
    struct Mesh {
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

    /// The square x0..x1, y0..y1 in the plane z: vertices BL, TL, TR, BR; triangle 0 = (BL, TL,
    /// TR) (where y - y0 > x - x0), triangle 1 = (BL, TR, BR).
    fn square(x0: f32, x1: f32, y0: f32, y1: f32, z: f32, opaque: bool) -> Mesh {
        Mesh {
            verts: vec![[x0, y0, z], [x0, y1, z], [x1, y1, z], [x1, y0, z]],
            indices: vec![0, 1, 2, 0, 2, 3],
            opaque,
        }
    }

    /// An identity instance: mask `mask`, contribution `contrib`, flags 0.
    fn instance(mask: u32, contrib: u32, blas: u64) -> [u8; 64] {
        let mut inst = [0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
            .iter()
            .enumerate()
        {
            inst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&(mask << 24).to_le_bytes());
        inst[52..56].copy_from_slice(&contrib.to_le_bytes());
        inst[56..64].copy_from_slice(&blas.to_le_bytes());
        inst
    }

    fn blas_build(va: u64, meshes: &[Mesh]) -> RtBuild {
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

    fn tlas_build(va: u64, instances: &[[u8; 64]]) -> RtBuild {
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

    /// Mesh buffer A of a square (part 2, 4.1): hdr0 = 1 -> pbase = (16 & 0x1ffff0) | 12 = 28;
    /// hdr1 = 2; Q0 = Q1 = 0 (bytes 12, 16: ib = 0) -> base16 = 28 + 8 + 0 = 36. Primitive 0's
    /// word (byte 28) P = 0 | 1 << 7 | 2 << 14 = 0x8080: slots (P << 1) & 0xfe = 0, (P >> 6) & 0xfe
    /// = 2, (P >> 13) & 0xfe = 4 -> bytes 36, 38, 40 -> slots 0, 1, 2; primitive 1's (byte 32)
    /// P = 2 << 7 | 3 << 14 = 0xc100: 0, 4, 6 -> slots 0, 2, 3. The 16-bit slots at 36: 0, 1, 2, 3
    /// (the vertices): (i0, i1, i2) = (0, 1, 2) and (0, 2, 3), the square's index list.
    fn mesh_a() -> Vec<u32> {
        let mut a = vec![0u32; 12];
        a[0] = 1;
        a[1] = 2;
        a[7] = 0x8080;
        a[8] = 0xc100;
        a[9] = 1 << 16; // slots 0, 1 at bytes 36, 38
        a[10] = 2 | 3 << 16; // slots 2, 3 at bytes 40, 42
        a
    }

    /// Seven particles of emitter 1 (count t259[1] = 7, base t260[1].dw2 = 2: records 2..8 of
    /// u31; records 0, 1, 9 and lanes 7..63 untouched), the scene, the expected records. Every
    /// value is worked out from the decode (part 1, part 2):
    ///
    /// Curves (b34 dw22, 23, 9, 10, 11, 12 = ids 1..6; header texel (id, 0) of t270, 16 x 2):
    ///   tNorm = sat(0.5 * rcp(1)) = 0.5 (dw17 = 0.5, dw16 = 1) for every particle.
    ///   One layer (E 0x4e4 nL = 1, k = E 0x578 = 5: no special stage), enabled only for id 1
    ///   (E 0x4e8 = 1 << 1), weights from the emitter (E 0x518 = 0), lerp mode (E 0x548 = 0).
    ///   C1 (id 1): header (50, 50, 0, 0) is no NaN: base (50, 50). Layer 0: V = t271 texel
    ///     ((0 >> 2) + ((1 << 2) & 12), 1 >> 2) = (4, 0) .x = 0.25 != 0; byte b = 1 of W0 = E 0x4d8
    ///     = 0xff00: w = sat(255 * 1/255) = 1, wl = 1, wm = 0; s = t271 at (0.5, 0.25): row 0
    ///     between texels 7 and 8, both (70, 70): s = 70. fm = fma(69, 0, 1) = 1, acc = fma(70 -
    ///     50, 1, 50) = 70, mult = 1. X = 70, Yd = fma(1, 70, -70) = 0 -> 2^-24 * 0 = 0:
    ///     C1 = fma(0, r37, 70) = 70 for every seed.
    ///   C2 (id 2): header (NaN, 0, 0, 0.75): V = 0.001 * 0 + 0.75: row 1 of t270 at u = 0.5
    ///     (texels (7, 1), (8, 1) = 0): C2 = 0 -> rx = ry = 0 (no jitter of the bounce).
    ///   C3, C4 (ids 3, 4): (2, 2): dx = dy = 0, sx0 = sy0 = 2 (any hash); E 0x264 = 0x26c =
    ///     0x270 = 1: sizeX = sizeY = 2. C5 (id 5): (1, 1, 1, 1): h* = 0.5, eX = eY = eZ = eW = 1.
    ///     F = E 0x258 = 4: no C6 term. e1 = e2 = 1, r = 0.25 (E 0x36c) * sqrt(2) = 0.35355338,
    ///     rad = max(0.1 (E 0x370), r) = 0.35355338: ext = |P - P0| + 0.35355338.
    /// Drop test: E 0x380 = 1 (no chance drop), E 0x37c = 0.25 <= tNorm; only flags & 12 drop.
    /// Mask: E 0x384 = 0x11: bit 0 -> s41 = 0x40; bit 4: the ground byte; bit 16 clear (no force).
    /// b0 dw52..55 = 0: the ray's origin O = P0 exactly (positions in [0, 32): cx = cy = 0).
    ///
    /// Scene (t383): instance 0 = floor (mask 0x40, contribution 0): one opaque square x, y 0..32
    /// at z = 0 -> material 0. Instance 1 (mask 0x40, contribution 2): geometry 0 a far triangle,
    /// geometry 1 a NON-opaque square x, y 16..32 at z = 1 -> any-hit material (2 & 0x3fff) + 1 =
    /// 3. Instance 2 (mask 0x80: left out by s41 = 0x40): an opaque square x 0..16, y 24..32 at z = 2.
    /// Material 0 (floor): R0 = 0 (rest test runs), R2 = 0x77 = t13 dw452, R3 = heap 1 (A), R4 =
    /// heap 2 (B), R9 = 64, R10 = 8, R11 = 2, R5 = R12 = 0: normal word at B byte 64 + 8 i is
    /// 0x80000000 for vertices 0..3 (sign set: OCT10 of x = y = 0 -> (-1, -1): z = -1, t = 1,
    /// xx = yy = 0 -> (0, 0, -1)); other slots garbage. Material 3: R0 = 64 (no rest test), R2 =
    /// 0x77, R3 = heap 3, R4 = heap 4, R13 = heap 5 (alpha), st (R17..20) = (1/16, 1/16, -1, -1),
    /// R21 thr = 0.5, normals the word 0 (OCT8 of bytes 0, 0 -> (0, 0, -1)). B of material 3:
    /// H (byte 12) = 0x4042: fmt 2, stride (H >> 3) & 60 = 8, off (H >> 7) & 0x1fffffc = 128: the
    /// UVs at 128 + 8 i are the vertex's (x, y), so u' = x / 16 - 1, v' = y / 16 - 1. The alpha
    /// texture is 2 x 1: alpha 0 at texel 0, 1 at texel 1 (wrap, bilinear: u' 0.25 -> 0, 0.75 -> 1).
    /// t369 (normal matrices, element = InstanceIndex & 0x7fff): [0] identity, [1] the rows
    /// (0, 0, 1), (0, 1, 0), (1, 0, 0), [2] 0.
    /// Kill: E 0x378 = 0.5; die iff r47 * 2^-24 <= 0.5, r47 = HASH1(mad24(C, seed, 0x3c6ef35f),
    /// 0x5fc7248a): seed 1 -> 12982082 (0.774, no), 2 -> 6122703 (0.365, dies), 3 -> 8428312
    /// (0.502, no), 4 -> 4497249 (0.268, dies), 10 -> 8796758 (0.524, no).
    /// Response common: rest test spd = (0.01 * dw12) * C1 = 0.7 dw12; floor N = M (0, 0, -1) =
    /// (0, 0, -1); dist = ((P0 - pos) + tp D) . N, tp = t - 0.01; pos += dist N.
    ///
    /// gid 0 (p 2): P0 (8, 4, 3) -> pos (8, 4, -1), dir (0.6, 0, -0.8), dw12 10, seed 1. D = (0, 0,
    ///   -1), ext 4.354, floor at t = 3 (triangle 1: (BL, TR, BR), bary (0.125, 0.125), the same
    ///   normal at every vertex): N = (0, 0, -1). vn = 2 (-0.8 * -1) = 1.6, R = dir - 1.6 N =
    ///   (0.6, 0, 0.8); V = R, V.N = -0.8 < 0: dir = R. spd = 7, 49 > 1: no rest. tp = 2.99,
    ///   hz = 4 - 2.99 = 1.01, dist = -1.01: pos (8, 4, 0.01). Flags 0 | 2 = 2, lives.
    /// gid 1 (p 3): P0 (20, 4, 5) -> pos (20, 4, 3): ext = 2.354 < 5 to the floor: no hit; unchanged.
    /// gid 2 (p 4): flags 4 (& 12): dropped before the ray; unchanged.
    /// gid 3 (p 5): P0 (12, 20, 1) -> pos (12, 20, -0.5), dir (0, 0, -1), dw12 1, seed 3: floor at
    ///   t = 1; R = (0, 0, 1) (vn = 2), V.N = -1: dir = R. spd = 0.7, spd^2 = 0.49, !(1 < 0.49): at
    ///   rest: flags 0 | 6 = 6, dw12 = 0. tp = 0.99, hz = 1.5 - 0.99 = 0.51: pos (12, 20, 0.01). Lives.
    /// gid 4 (p 6): P0 (20, 24, 3) -> pos (20, 24, -1), dir (0.6, 0, -0.8), dw12 10, seed 2: the
    ///   non-opaque square at t = 2, triangle 0 (bary (0.25, 0.25)): UV = 0.5 (16, 16) + 0.25 (16,
    ///   32) + 0.25 (32, 32) = (20, 24): u' = 0.25, alpha 0 < 0.5: rejected. Floor at t = 3: as
    ///   gid 0: dir (0.6, 0, 0.8), dw12 7, pos (20, 24, 0.01); dies: flags 2 | 8 = 10.
    /// gid 5 (p 7): P0 (28, 20, 3) -> pos (28, 20, -1), dir (0.6, 0, -0.8), dw12 10, seed 10: the
    ///   non-opaque square at t = 2, triangle 1 (bary (0.25, 0.5)): UV = 0.25 (16, 16) + 0.25 (32,
    ///   32) + 0.5 (32, 16) = (28, 20): u' = 0.75, alpha 1 >= 0.5: accepted, the closest hit.
    ///   Material ((2 + 1) & 0x3fff) = 3, InstanceIndex 1: N = normalize(M1 (0, 0, -1)) = (-1, 0, 0).
    ///   vn = 2 (0.6 * -1) = -1.2, R = dir + 1.2 N = (-0.6, 0, -0.8); V = R, V.N = 0.6: not < 0,
    ///   dir = V = (-0.6, 0, -0.8). No rest test (R0 & 64). dist = (0 + 1.99 * 0) * -1 = 0: pos
    ///   unchanged (28, 20, -1). dw12 7, flags 2, lives.
    /// gid 6 (p 8): P0 (6, 28, 3) -> pos (6, 28, 0.2), dir (0, 0.6, -0.8), dw12 10, seed 4: the
    ///   square at z = 2 is left out by the mask; the floor at t = 3 < ext = 2.8 + 0.354 (inside
    ///   the radius past the step's end): R = (0, 0.6, 0.8) = dir; tp = 2.99, hz = 2.8 - 2.99 =
    ///   -0.19, dist = 0.19: pos (6, 28, 0.01); dw12 7; dies: flags 10.
    /// The ground byte (E 0x384 bit 4), every valid particle: flags bit 2 clear -> 127; set (gid 2:
    ///   flags 4, gid 3: 6) -> t12 dw158 = dw159 = 0.5, dw160 = 0: gx = gy = 0.5, ax = ay = 0, d =
    ///   0 + (dw161 1 - 1) = 0, fade = sat(1 - 0 * 1) = 1 > 0: t265 (1 x 1, 1.0) at (0.5, 0.5): c =
    ///   1 * (2 - 1) = 1, b = 127 + 127 = 254. dw13 = (0x00abcdef & 0xffffff) | b << 24.
    /// u32[1] = 100 - 2 (gids 4, 6) = 98; u32[0] = 55.
    #[test]
    fn rt_collision_bounce_miss_drop_rest_alpha_and_mask() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let kernels = kernels(host).expect("the kernel");

        let blas_f = [square(0.0, 32.0, 0.0, 32.0, 0.0, true)];
        let blas_n = [
            Mesh {
                verts: vec![
                    [100.0, 100.0, 1.0],
                    [101.0, 100.0, 1.0],
                    [100.0, 101.0, 1.0],
                ],
                indices: vec![0, 1, 2],
                opaque: false,
            },
            square(16.0, 32.0, 16.0, 32.0, 1.0, false),
        ];
        let blas_x = [square(0.0, 16.0, 24.0, 32.0, 2.0, true)];
        let mut mem: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_f, va_n, va_x, va_t) = (va[0], va[1], va[2], va[3]);
        let insts = [
            instance(0x40, 0, va_f),
            instance(0x40, 2, va_n),
            instance(0x80, 0, va_x),
        ];
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [
            blas_build(va_f, &blas_f),
            blas_build(va_n, &blas_n),
            blas_build(va_x, &blas_x),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        assert!(
            rt_accel::encode_build_on(
                host,
                &cmd,
                &mut views,
                &mut scratch,
                &tlas_build(va_t, &insts),
                1
            )
            .is_some()
        );
        let t383 = rt_accel::get_tlas(va_t).unwrap();
        let meta = t383.instance_meta.clone().unwrap();

        let f = |x: f32| x.to_bits();
        // Emitter 1's record at 1420 (emitter 0's is zero: mask 0, every particle would miss).
        let e = 1420usize;
        let t269 = buf(
            host,
            2 * 1420,
            &[
                (e + 0x258, 4),
                (e + 0x264, f(1.0)),
                (e + 0x26c, f(1.0)),
                (e + 0x270, f(1.0)),
                (e + 0x36c, f(0.25)),
                (e + 0x370, f(0.1)),
                (e + 0x374, f(1.0)),
                (e + 0x378, f(0.5)),
                (e + 0x37c, f(0.25)),
                (e + 0x380, f(1.0)),
                (e + 0x384, 0x11),
                (e + 0x4d8, 0xff00),
                (e + 0x4e4, 1),
                (e + 0x4e8, 2),
                (e + 0x518, 0),
                (e + 0x548, 0),
                (e + 0x578, 5),
            ],
        );
        let t259 = buf(host, 8, &[(0, 999), (4, 7)]);
        let t260 = buf(host, 24, &[(8, 500), (20, 2)]);
        let b34 = buf(
            host,
            96,
            &[
                (9 * 4, 3),
                (10 * 4, 4),
                (11 * 4, 5),
                (12 * 4, 6),
                (22 * 4, 1),
                (23 * 4, 2),
            ],
        );
        let b0 = buf(host, 256, &[]);
        // Particles: (P0, pos, dir, dw12, seed, flags).
        type P = ([f32; 3], [f32; 3], [f32; 3], f32, u32, u32);
        let parts: [P; 7] = [
            (
                [8.0, 4.0, 3.0],
                [8.0, 4.0, -1.0],
                [0.6, 0.0, -0.8],
                10.0,
                1,
                0,
            ),
            (
                [20.0, 4.0, 5.0],
                [20.0, 4.0, 3.0],
                [0.0, 0.0, -1.0],
                10.0,
                11,
                0,
            ),
            (
                [10.0, 2.0, 1.0],
                [10.0, 2.0, -1.0],
                [0.0, 0.0, -1.0],
                10.0,
                5,
                4,
            ),
            (
                [12.0, 20.0, 1.0],
                [12.0, 20.0, -0.5],
                [0.0, 0.0, -1.0],
                1.0,
                3,
                0,
            ),
            (
                [20.0, 24.0, 3.0],
                [20.0, 24.0, -1.0],
                [0.6, 0.0, -0.8],
                10.0,
                2,
                0,
            ),
            (
                [28.0, 20.0, 3.0],
                [28.0, 20.0, -1.0],
                [0.6, 0.0, -0.8],
                10.0,
                10,
                0,
            ),
            (
                [6.0, 28.0, 3.0],
                [6.0, 28.0, 0.2],
                [0.0, 0.6, -0.8],
                10.0,
                4,
                0,
            ),
        ];
        let record = |pt: &P| -> [u32; 24] {
            let mut r = [0u32; 24];
            for i in 0..24 {
                r[i] = 0x5000 + i as u32;
            }
            (r[0], r[1], r[2]) = (f(pt.1[0]), f(pt.1[1]), f(pt.1[2]));
            (r[9], r[10], r[11]) = (f(pt.2[0]), f(pt.2[1]), f(pt.2[2]));
            r[12] = f(pt.3);
            r[13] = 0x00ab_cdef;
            r[14] = pt.4;
            (r[16], r[17]) = (f(1.0), f(0.5));
            r[19] = pt.5;
            (r[20], r[21]) = (0, 0);
            r
        };
        const SENTINEL: u32 = 0xdead_beef;
        let mut u31_words: Vec<(usize, u32)> = (0..10 * 24).map(|i| (i * 4, SENTINEL)).collect();
        let mut t389_words = Vec::new();
        for (gid, pt) in parts.iter().enumerate() {
            let p = 2 + gid;
            for (i, w) in record(pt).iter().enumerate() {
                u31_words[p * 24 + i].1 = *w;
            }
            for k in 0..3 {
                t389_words.push((p * 12 + k * 4, f(pt.0[k])));
            }
        }
        let u31 = buf(host, 10 * 96, &u31_words);
        let t389 = buf(host, 10 * 12, &t389_words);
        let m = |r: usize, dw: usize| r * 116 + dw * 4;
        let t368 = buf(
            host,
            4 * 116,
            &[
                (m(0, 0), 0),
                (m(0, 2), 0x77),
                (m(0, 3), 1),
                (m(0, 4), 2),
                (m(0, 9), 64),
                (m(0, 10), 8),
                (m(0, 11), 2),
                (m(2, 0), 0x4000),
                (m(2, 2), 0x55),
                (m(3, 0), 64),
                (m(3, 2), 0x77),
                (m(3, 3), 3),
                (m(3, 4), 4),
                (m(3, 9), 64),
                (m(3, 10), 8),
                (m(3, 11), 2),
                (m(3, 13), 5),
                (m(3, 17), f(0.0625)),
                (m(3, 18), f(0.0625)),
                (m(3, 19), f(-1.0)),
                (m(3, 20), f(-1.0)),
                (m(3, 21), f(0.5)),
            ],
        );
        let t13 = buf(host, 2048, &[(0x710, 0x77)]);
        let t369 = buf(
            host,
            3 * 64,
            &[
                (0, f(1.0)),
                (20, f(1.0)),
                (40, f(1.0)),
                (64 + 8, f(1.0)),
                (64 + 20, f(1.0)),
                (64 + 32, f(1.0)),
            ],
        );
        let t12 = buf(
            host,
            2048,
            &[
                (158 * 4, f(0.5)),
                (159 * 4, f(0.5)),
                (160 * 4, f(0.0)),
                (161 * 4, f(1.0)),
                (162 * 4, f(0.0)),
                (163 * 4, f(0.0)),
            ],
        );
        let u32b = buf(host, 8, &[(0, 55), (4, 100)]);

        // The heap's buffers: A (both squares' index data), B of the floor (normals), B of the
        // non-opaque square (H, normals, UVs).
        let words = |v: &[u32]| {
            v.iter()
                .enumerate()
                .map(|(i, w)| (i * 4, *w))
                .collect::<Vec<_>>()
        };
        let a_f = buf(host, 48, &words(&mesh_a()));
        let mut bf = vec![0u32; 32];
        for i in 0..4 {
            bf[16 + 2 * i] = 0x8000_0000;
        }
        for i in 4..8 {
            bf[16 + 2 * i] = 0x3fff_ffff;
        }
        let b_f = buf(host, 128, &words(&bf));
        let a_n = buf(host, 48, &words(&mesh_a()));
        let mut bn = vec![0u32; 40];
        bn[3] = 0x4042;
        for (i, (x, y)) in [(16.0f32, 16.0f32), (16.0, 32.0), (32.0, 32.0), (32.0, 16.0)]
            .into_iter()
            .enumerate()
        {
            bn[32 + 2 * i] = f(x);
            bn[32 + 2 * i + 1] = f(y);
        }
        for i in 4..8 {
            bn[16 + 2 * i] = 0x3fff_ffff;
        }
        let b_n = buf(host, 160, &words(&bn));
        let alpha = tex(host, MTLPixelFormat::RGBA8Unorm, 2, 1, 4, |x, _| {
            vec![0, 0, 0, if x == 1 { 255 } else { 0 }]
        });
        let heap_bufs = [&a_f, &b_f, &a_n, &b_n];
        let heap = host
            .device
            .newBufferWithLength_options(6 * 24, MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        let mut entries = [[0u64; 3]; 6];
        for (i, b) in heap_bufs.iter().enumerate() {
            entries[1 + i] = [b.0.gpuAddress(), 0, b.0.length() as u64];
        }
        entries[5] = [0, alpha.gpuResourceID().to_raw(), 0];
        // SAFETY: six entries of three words.
        unsafe {
            heap.contents()
                .as_ptr()
                .cast::<[[u64; 3]; 6]>()
                .write(entries)
        };
        let heap = Shared(heap);

        // t270: (1, 0) C1 (50, 50), (2, 0) C2 (NaN, 0, 0, 0.75), (3, 0), (4, 0) (2, 2), (5, 0)
        // (1, 1, 1, 1), (6, 0) (9, 9, 9, 9); row 1 zero. t271: (4, 0) .x 0.25; (7, 0), (8, 0) (70, 70).
        let t270 = tex(host, MTLPixelFormat::RGBA16Float, 16, 2, 8, |x, y| {
            match (x, y) {
                (1, 0) => h4([0x5240, 0x5240, 0, 0]),
                (2, 0) => h4([0x7e00, 0, 0, 0x3a00]),
                (3, 0) | (4, 0) => h4([0x4000, 0x4000, 0, 0]),
                (5, 0) => h4([0x3c00; 4]),
                (6, 0) => h4([0x4880; 4]),
                _ => h4([0; 4]),
            }
        });
        let t271 = tex(host, MTLPixelFormat::RGBA16Float, 16, 2, 8, |x, y| {
            match (x, y) {
                (4, 0) => h4([0x3400, 0, 0, 0]),
                (7, 0) | (8, 0) => h4([0x5460, 0x5460, 0, 0]),
                _ => h4([0; 4]),
            }
        });
        let t265 = tex(host, MTLPixelFormat::R16Float, 1, 1, 2, |_, _| {
            0x3c00u16.to_le_bytes().to_vec()
        });

        let args = Args {
            dw0: 1,
            b259: 8,
            f259: 0,
            b260: 24,
            b269: 2 * 1420,
            n31: 10,
            n389: 10,
            n368: 4,
            b13: 2048,
            n369: 3,
            b12: 2048,
            n32: 2,
            b0: 256,
            b34: 96,
            nheap: 6,
            nmeta: 3,
        };
        let bound = Bound {
            tlas: &t383,
            meta: &meta,
            buffers: [
                &t259, &t260, &t269, &u31, &t389, &t368, &t13, &t369, &t12, &u32b, &b0, &b34,
            ],
            heap: &heap,
            textures: [&t270, &t271, &t265],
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
        encode(&encoder, kernels, &bound);
        for b in heap_bufs {
            encoder.useResource_usage(ProtocolObject::from_ref(&*b.0.0), MTLResourceUsage::Read);
        }
        encoder.useResource_usage(ProtocolObject::from_ref(&*alpha.0), MTLResourceUsage::Read);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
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

        // Expected records: (pos, dir, dw12, flags, ground byte), from the comment above.
        type W = ([f32; 3], [f32; 3], f32, u32, u32);
        let want: [W; 7] = [
            ([8.0, 4.0, 0.01], [0.6, 0.0, 0.8], 7.0, 2, 127),
            ([20.0, 4.0, 3.0], [0.0, 0.0, -1.0], 10.0, 0, 127),
            ([10.0, 2.0, -1.0], [0.0, 0.0, -1.0], 10.0, 4, 254),
            ([12.0, 20.0, 0.01], [0.0, 0.0, 1.0], 0.0, 6, 254),
            ([20.0, 24.0, 0.01], [0.6, 0.0, 0.8], 7.0, 10, 127),
            ([28.0, 20.0, -1.0], [-0.6, 0.0, -0.8], 7.0, 2, 127),
            ([6.0, 28.0, 0.01], [0.0, 0.6, 0.8], 7.0, 10, 127),
        ];
        let close =
            |got: u32, want: f32| (f32::from_bits(got) - want).abs() <= 1e-5 * want.abs().max(1.0);
        let mut failures = Vec::new();
        for (gid, (w, pt)) in want.iter().zip(parts.iter()).enumerate() {
            let p = 2 + gid;
            let got: Vec<u32> = (0..24).map(|i| dword(&u31, p * 24 + i)).collect();
            let mut exact = record(pt);
            exact[13] = (0x00ab_cdef & 0x00ff_ffff) | w.4 << 24;
            exact[19] = w.3;
            for i in 0..24 {
                let ok = match i {
                    0..=2 => close(got[i], w.0[i]),
                    9..=11 => close(got[i], w.1[i - 9]),
                    12 => close(got[i], w.2),
                    _ => got[i] == exact[i],
                };
                if !ok {
                    failures.push(format!(
                        "gid {gid} (record {p}) dword {i}: got {:#010x} ({}), want {}",
                        got[i],
                        f32::from_bits(got[i]),
                        match i {
                            0..=2 => format!("{}", w.0[i]),
                            9..=11 => format!("{}", w.1[i - 9]),
                            12 => format!("{}", w.2),
                            _ => format!("{:#010x}", exact[i]),
                        }
                    ));
                }
            }
        }
        for p in [0usize, 1, 9] {
            if (0..24).any(|i| dword(&u31, p * 24 + i) != SENTINEL) {
                failures.push(format!("record {p}: written by no particle"));
            }
        }
        if (dword(&u32b, 0), dword(&u32b, 1)) != (55, 98) {
            failures.push(format!(
                "u32 = ({}, {}), want (55, 98)",
                dword(&u32b, 0),
                dword(&u32b, 1)
            ));
        }
        // Counters: 7 particles, 1 dropped, 0 not finite, 6 rays, 5 hits, 2 non-opaque candidates
        // (gids 4, 5), 0 ignored by the material word, 1 accepted (gid 5), 5 responses, 1 at
        // rest, 2 killed, 2 ground samples (gids 2, 3).
        let want_counts = [7, 1, 0, 6, 5, 2, 0, 1, 5, 1, 2, 2];
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        for v in [va_f, va_n, va_x, va_t] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop((blas_f, blas_n, blas_x, mem));
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
