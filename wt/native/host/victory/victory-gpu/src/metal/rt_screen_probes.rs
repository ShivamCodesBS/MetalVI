//! `XH_GPU_RT=metal`: the title's `CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar`
//! (f22a76fcb967ee59) as a hand-written Metal kernel on the host's own ray structures
//! (`rt_accel`). The kernel is `rt_screen_probes.metal`; what it was written from is
//! `analysis/decoded/work-rt/f22a76fc-part1.md` and `-part2.md`. This file finds the title's
//! resources for it (the two tables of the program's root signature, by the offsets the program
//! itself loads them from) and dispatches it in the title's place.
//!
//! The program traces one ray a thread for the screen probes: rays starting farther than a
//! radius from the camera on the far top level (t356), nearer ones on the near one (t355) and,
//! on a miss, again on the far one from where they leave the radius; rays without a hit and
//! near hits are traced once more on t357 for a flag. It writes a record of three words a ray
//! (u44), a packed side record (u46), the ray's shading bin (u42) and the bins' histogram
//! (u45), and marks cells of two voxel grids (u9, u10).

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceUsage,
};

use super::draw::table;
use super::exec::Run;
use super::record::DrawCall;
use super::rt_accel;
use super::rt_common::buffer;
use super::{Buffer, Host};

pub(super) const HASH: &str = "f22a76fcb967ee59";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_screen_probes.metal")
);

/// The kernel's group: the console's wave of 32, one dimension (v0 is the thread index).
const GROUP: [u32; 3] = [32, 1, 1];

/// Counters the kernel adds to (see the kernel's `stats`).
const STATS: usize = 16;

struct Kernels {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    stats: Buffer,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

fn compile(host: &Host) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    // (The program tests origins and directions for NaN and infinity, and its arithmetic is
    // IEEE: no fast math.)
    opts.setMathMode(MTLMathMode::Safe);
    // (`XH_GPU_RT_FASTMATH=1`: fast math and the text `rt_common::fast_source` makes; off: as here.)
    let (mode, source) = super::rt_common::prepare(SOURCE);
    opts.setMathMode(mode);
    let lib: Retained<ProtocolObject<dyn MTLLibrary>> = match host
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts))
    {
        Ok(lib) => lib,
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: the screen probe kernel does not compile: {}",
                e.localizedDescription()
            );
            return None;
        }
    };
    let func = lib.newFunctionWithName(&NSString::from_str("cs_screen_probes_trace_rays"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the screen probe kernel: {}",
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
                (STATS * 4) as usize,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )?);
            Some(Kernels {
                pipeline: compile(host)?,
                stats,
            })
        })
        .as_ref()
}

/// The kernel's `Args`: element counts (bytes for the constant views t16, b3, t12) of its buffers.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Args {
    n391: u32,
    n392: u32,
    n346: u32,
    n380: u32,
    b16: u32,
    bb3: u32,
    n386: u32,
    b12: u32,
    n340: u32,
    n10: u32,
    n9: u32,
    n44: u32,
    n46: u32,
    n42: u32,
    n45: u32,
    /// t386's DXGI format (0: structured or raw).
    f386: u32,
    /// The DXGI formats of t391, t392, t346, u10, u9, u44, u46, u42.
    formats: [u32; 8],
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

/// Whether the program's `buffer_load_format_x` / `buffer_store_format_xyzw` /
/// `buffer_atomic_add` on the view are plain 32-bit words: a structured or raw view, or one
/// channel of 32 bits (R32_TYPELESS, R32_FLOAT, R32_UINT, R32_SINT). Such a format converts
/// nothing on the console, so the kernel's word loads and stores are the same bits.
fn one_word(handle: u64) -> bool {
    matches!(view_format(handle), Some(0 | 39 | 41 | 42 | 43))
}

/// The formats `rt_common.metal`'s `load_format_x` reads as the console's typed load does.
fn typed(handle: u64) -> Option<u32> {
    let f = view_format(handle)?;
    if matches!(f, 0 | 39 | 41 | 42 | 43 | 54 | 56 | 57 | 61 | 62) {
        return Some(f);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("[xhost] rt-metal: screen probes: a typed view of DXGI format {f} the kernel has no load for"));
    None
}

/// The bytes of an element of a view of DXGI format `format` (`load_format_x`'s formats).
fn element(format: u32) -> u64 {
    match format {
        54 | 56 | 57 => 2,
        61 | 62 => 1,
        _ => 4,
    }
}

/// The elements of `size` bytes the view at `handle` holds.
fn count(handle: u64, size: u64) -> u32 {
    super::heaps::buffer_range(handle)
        .map_or(0, |(_, len)| (len / size).min(u64::from(u32::MAX)) as u32)
}

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    let host = run.host;
    let kernels = kernels(host).ok_or("screen probes: the kernel is not there")?;
    let root = record.root();
    // T4 = user data 4 = root table 0; T5 = user data 5 = root table 1 (part 1, section 1).
    let t4 = table(root, 0).ok_or("screen probes: no root table 0")?;
    let t5 = table(root, 1).ok_or("screen probes: no root table 1")?;
    let h4 = |dword: u64| t4 + dword * 4;
    let h5 = |dword: u64| t5 + dword * 4;

    let tlas = |handle: u64,
                none: &'static str,
                unbuilt: &'static str|
     -> Result<std::sync::Arc<rt_accel::RtTlasEntry>, &'static str> {
        let va = rt_accel::tlas_va_from_handle(handle).ok_or(none)?;
        rt_accel::get_tlas(va).ok_or(unbuilt)
    };
    let near = tlas(
        h5(24),
        "screen probes: no address of t355 (near)",
        "screen probes: t355 (near) is not built yet",
    )?;
    let far = tlas(
        h5(8),
        "screen probes: no address of t356 (far)",
        "screen probes: t356 (far) is not built yet",
    )?;
    let t357 = tlas(
        h5(48),
        "screen probes: no address of t357",
        "screen probes: t357 is not built yet",
    )?;
    let meta_near = near
        .instance_meta
        .clone()
        .ok_or("screen probes: t355 has no instance records")?;
    let meta_far = far
        .instance_meta
        .clone()
        .ok_or("screen probes: t356 has no instance records")?;

    // The views the program reads with format loads / writes with format stores: one 32-bit
    // channel each (part 2, UNSURE 2), else refused.
    for (dword, table4, what) in [(
        64,
        false,
        "screen probes: u45 is not a buffer of 32-bit words",
    )] {
        if !one_word(if table4 { h4(dword) } else { h5(dword) }) {
            return Err(what);
        }
    }

    macro_rules! buf {
        ($handle:expr, $least:expr, $writes:expr, $what:literal) => {
            buffer(run, $handle, $least, $writes)
                .ok_or(concat!("screen probes: no buffer ", $what))?
        };
    }
    let t391 = buf!(h5(16), 4, false, "t391 (group headers)");
    let t392 = buf!(h5(0), 4, false, "t392 (ray slots)");
    let t346 = buf!(h4(56), 4, false, "t346 (ray directions)");
    let t380 = buf!(h5(56), 12, false, "t380 (probes)");
    let t16 = buf!(h5(40), 288, false, "t16 (view)");
    let b3 = buf!(h5(112), 512, false, "b3");
    let t386 = buf!(h5(32), 4, false, "t386 (start distances)");
    let t12 = buf!(h4(224), 2044, false, "t12 (cascades)");
    let t340 = buf!(h4(152), 116, false, "t340 (materials)");
    let u10 = buf!(h5(72), 4, true, "u10 (grid B)");
    let u9 = buf!(h4(944), 4, true, "u9 (grid A)");
    let u44 = buf!(h5(88), 12, true, "u44 (ray records)");
    let u46 = buf!(h5(96), 4, true, "u46");
    let u42 = buf!(h5(80), 4, true, "u42 (bins)");
    let u45 = buf!(h5(64), 4, true, "u45 (bin histogram)");
    let args = Args {
        n391: count(
            h5(16),
            element(typed(h5(16)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n392: count(
            h5(0),
            element(typed(h5(0)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n346: count(
            h4(56),
            element(typed(h4(56)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n380: count(h5(56), 12),
        b16: count(h5(40), 1),
        bb3: count(h5(112), 1),
        n386: count(h5(32), 1),
        b12: count(h4(224), 1),
        n340: count(h4(152), 116),
        n10: count(
            h5(72),
            element(typed(h5(72)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n9: count(
            h4(944),
            element(typed(h4(944)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n44: count(
            h5(88),
            element(typed(h5(88)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n46: count(
            h5(96),
            element(typed(h5(96)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n42: count(
            h5(80),
            element(typed(h5(80)).ok_or(
                "screen probes: a typed view of a format the kernel has no load or store for",
            )?),
        ),
        n45: count(h5(64), 4),
        f386: typed(h5(32))
            .ok_or("screen probes: t386 is a typed view of a format the kernel has no load for")?,
        formats: [
            h5(16),
            h5(0),
            h4(56),
            h5(72),
            h4(944),
            h5(88),
            h5(96),
            h5(80),
        ]
        .map(|h| typed(h).unwrap_or(0)),
    };

    let (encoder, call) = run.native_pass_shared(record)?;
    note_call(&call);
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    let bound = Bound {
        tlases: [&near, &far, &t357],
        metas: [&meta_near, &meta_far],
        buffers: [
            &t391, &t392, &t346, &t380, &t16, &b3, &t386, &t12, &t340, &u10, &u9, &u44, &u46, &u42,
            &u45,
        ],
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
        "last call {last}; dispatches={} lanes={} rays={} far={} far_hits={} near={} near_hits={} retries={} retry_hits={} t357_missed={} t357_missed_flags={} t357_near={} t357_near_flags={} non_opaque={} non_opaque_committed={} grid_a_marks={} grid_b_marks={}",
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
        w[15],
    )
}

/// What the kernel is given, in the order of its arguments.
struct Bound<'a> {
    /// t355 (near), t356 (far), t357.
    tlases: [&'a rt_accel::RtTlasEntry; 3],
    /// The instance records of t355 and t356 (t357's hits are not read past their t and face).
    metas: [&'a Buffer; 2],
    /// t391, t392, t346, t380, t16, b3, t386, t12, t340, u10, u9, u44, u46, u42, u45: buffer and offset.
    buffers: [&'a (Buffer, usize); 15],
    args: Args,
}

/// Sets the kernel and everything it reads and writes on `encoder`.
fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernels: &Kernels,
    bound: &Bound<'_>,
) {
    encoder.setComputePipelineState(&kernels.pipeline);
    // SAFETY: every buffer is bound at an offset inside it; the arguments are copied.
    unsafe {
        for (index, t) in bound.tlases.into_iter().enumerate() {
            encoder.setAccelerationStructure_atBufferIndex(Some(&t.accel), index);
        }
        for (index, m) in bound.metas.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(m), 0, 3 + index);
        }
        for (index, (b, offset)) in bound.buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(b), *offset, 5 + index);
        }
        encoder.setBytes_length_atIndex(NonNull::from(&bound.args).cast(), size_of::<Args>(), 20);
        encoder.setBuffer_offset_atIndex(Some(&kernels.stats), 0, 21);
    }
    for t in bound.tlases {
        t.use_blases(encoder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::Shared;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{RtBuild, RtGeometrySpec};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLResourceOptions,
        MTLSize,
    };

    /// The kernel is Metal: it compiles and makes a pipeline on this machine's GPU.
    #[test]
    fn rt_screen_probes_kernel_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(compile(host).is_some(), "the kernel does not compile");
    }

    fn buf(host: &Host, bytes: usize, set: &[(usize, u32)], fill: u32) -> (Buffer, usize) {
        let b = host
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        // SAFETY: inside the buffer (whole words; the callers' offsets are below its length).
        unsafe {
            let p = b.contents().as_ptr().cast::<u32>();
            for i in 0..bytes.max(16) / 4 {
                p.add(i).write(fill);
            }
            for &(at, word) in set {
                b.contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<u32>()
                    .write_unaligned(word);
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

    /// A square in the plane z (x from x0 to x1, y from y0 to y1) as two triangles. `up`: the
    /// winding the program's culling keeps for rays going +z (clockwise seen from below:
    /// (BL, TL, TR), (BL, TR, BR), as `rt_shadow_rays`'s test proved for a +z ray); else the
    /// other winding, kept for rays going -z. `up`: triangle 0 = (BL, TL, TR) above the diagonal
    /// BL-TR, triangle 1 = (BL, TR, BR) below it; else triangle 0 = (BL, BR, TR) below,
    /// triangle 1 = (BL, TR, TL) above.
    fn square(x0: f32, x1: f32, y0: f32, y1: f32, z: f32, up: bool) -> (Vec<[f32; 3]>, Vec<u32>) {
        let v = vec![[x0, y0, z], [x0, y1, z], [x1, y1, z], [x1, y0, z]]; // BL, TL, TR, BR
        let i = if up {
            vec![0, 1, 2, 0, 2, 3]
        } else {
            vec![0, 3, 2, 0, 2, 1]
        };
        (v, i)
    }

    fn instance(tz: f32, id: u32, mask: u32, contrib: u32, flags: u32, blas: u64) -> [u8; 64] {
        let mut inst = [0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., tz]
            .iter()
            .enumerate()
        {
            inst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&(id | mask << 24).to_le_bytes());
        inst[52..56].copy_from_slice(&(contrib | flags << 24).to_le_bytes());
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

    fn mesh((verts, indices): (Vec<[f32; 3]>, Vec<u32>), opaque: bool) -> Mesh {
        Mesh {
            verts,
            indices,
            opaque,
        }
    }

    /// Five rays of one group (slots 2..6 of t392: the header names base 2, count 5) and the
    /// lanes 5..31 beyond the count. All probes sit on the view's axis (the view matrix gives
    /// P = (2 ndc x + 1.75, 0, 1) * depth, so pixel x 0 is x = 0 and pixel x 4 is x = 2 depth),
    /// b3 dword 25 = 0 (no pull-back), the cascade gives t-max = b3 dword 41 = 100, R = 10.
    ///
    /// Directions (part 1, B): ray word 0 is (0, 0, -1) exactly (u = v = 0: r = 0, phi = 0,
    /// k = 0, Dz = -|1 - 0|); ray word 4095 | 4095 << 13 is u = v = -4097 / 2^25, d = 0.99975586,
    /// r = 2^-12, phi = pi/4, D = (-2^-12, -2^-12, 0.99999994).
    ///
    /// lane 0: probe 0 (depth 32), ray 0, -z. |O| = 32 > R: traversal 1 on t356 from O' = 32 - 1e-4.
    ///         t356's instance 0 (z = 30) faces +z: culled; instance 2 (z = 25) has mask 0x01:
    ///         left out by 0xDA; instance 1 (z = 20, contribution 5, BLAS A geometry 1) is hit at
    ///         (0, 0), BLAS A's triangle 1 (BL, TR, TL) = ((-1,-3), (3,1), (-1,1)):
    ///         barycentrics (0.25, 0.5). t = 11.9999, v23 = t + 1e-4 = 12.0.
    ///         v15 = 31, v29 = 0, v20 = 0.5: A = 31 << 27 | u32(2047 * 0.5 = 1023.5) = 1023 << 16
    ///         | f16(12.0) = 0x4a00 -> 0xfbff4a00. B = InstanceIndex 1 << 17 | 0 | geometry 1 ->
    ///         0x00020001. C = hit | front | far | 0 | primitive 1 << 11 | u32(511.75) = 511 ->
    ///         0xe00009ff. u46 = 0. Bin: (1 + 5) & 0x3fff = 6, t340[6] = 0 < 0xffc00000 -> 6.
    ///         No traversal 5 (far). Grid B: P = (0, 0, 20), Q = (0, 0, 20.25); level 0
    ///         (scale 0.25, z 0.5 - 10) gives c = (0, 0, 0.125): inside; u = (0.5, 0.5, 0.5625),
    ///         cells x, y from 0 (xv = 1), z from 0 (zv = 1.125): the score is nz; z = 1 cells
    ///         tie, the first wins: (0, 0, 1) -> index 1 + 2 * (0 + 2 * (0 + 2 * 0)) = 1.
    ///         Grid A: depth 32 is not < 32: none.
    /// lane 1: probe 1 (depth 4, flag bit 0), ray 120 (> 119): start 0.02, O = (0, 0, 3.98),
    ///         near: traversal 2 on t355 from O' = 3.9799. Candidates: BLAS N geometry 1
    ///         triangle 1 at z = 3 (contribution 10 + 1 = 11: M = 0x4000): v24 = 0.9799,
    ///         v50 = (1 << 15) | 0x4000 | 11 = 0xc00b; geometry 0 at z = 2.5 (rec 10: M = 0x800):
    ///         v32 = 1.4799, v31 = (0x123 & 0x3ff) + 1 = 0x124. Committed: instance 0 (z = 1,
    ///         BLAS A geometry 1, opaque), t = 2.9799, triangle 1, barycentrics (0.25, 0.5).
    ///         v17 = v50 (0.9799 < 2.9799) = 0xc00b; v23 = 2.98, + 0.02 in G = 3.0.
    ///         v27 = 0x124 (1.4799 <= 2.9799). A = 31 << 27 | 1023 << 16 | f16(3.0) = 0x4200 ->
    ///         0xfbff4200. B = 0 << 17 | (0x124 << 10) & 0x1fc00 = 0x9000 | 1 -> 0x00009001.
    ///         Traversal 5 (near hit, flag bit 2 clear) on t357 from O: back face at z = 1
    ///         (tB = 2.98), front face at z = 0.5 (3.48, or none): (0.1 + 2.98 > tF) fails;
    ///         tB < tF and 2.98 >= 2.98 - 0.2: flag. C = hit | front | 0 | flag | 1 << 11 | 511 ->
    ///         0xd00009ff. Bin: 0 + 1 = 1, t340[1] = 0xffc00000: no bin.
    ///         Grid B: Q = (0, 0, 1.25): level 0 c.z = -9.375 is outside, level 1 (0.3 + 0.05 x,
    ///         0.3 + 0.05 y, 0.05 z - 1) gives (0.3, 0.3, -0.9375): u = (0.65, 0.65, 0.03125),
    ///         xv = 1.3, zv = 0.0625: dx, dy in (-0.8, 0.2), dz in (0.4375, 1.4375), score = nz:
    ///         best (1, 1, 1) -> 1 + 2 * (1 + 2 * (1 + 2 * 1)) = 15.
    ///         Grid A: P = (0, 0, 1): level 0 (0.1 x, 0.1 y, 0.02 z) = (0, 0, 0.02); 2 x 2 x 8:
    ///         u = (0.5, 0.5, 0.51), cells x, y from 0, z from i32(3.58) = 3 (zv = 4.08):
    ///         dz = -0.58 (score 0: no mark), 0.42 (marked): z + 8 (y + 2 x) = 4, 12, 20, 28.
    /// lane 2: probe 2 (depth 2), ray 2, +z. near: t355's triangles at z = 2.5 and 3 face -z:
    ///         culled; miss. Sphere: O' ~ (0, 0, 2.0001), tsph = sqrt(100 - |O'|^2 + (O'.D)^2)
    ///         - O'.D = 7.9999; retry on t356 from z ~ 10 with extent 92: instance 1 (z = 20)
    ///         faces -z: culled; instance 0 (z = 30, BLAS B, contribution 20) is hit at
    ///         x = y = 28 * -2^-12 = -0.0068359, BLAS B's triangle 1 (BL, TR, BR) =
    ///         ((-3,-1), (5,3), (5,-1)): u = (y + 1) / 4 = 0.248291, v = (x + 3 - 8 u) / 8 =
    ///         0.125854. Distance (tsph + 1e-4) + t = 28.0000017 (z 2 -> 30 over Dz).
    ///         A = 31 << 27 | u32(2047 v = 257.62) = 257 << 16 | f16(28.0) = 0x4f00 -> 0xf9014f00.
    ///         B = 0 | 0 | geometry 0 -> 0. C = hit | front | far | 0 | 1 << 11 | u32(2047 u =
    ///         508.25) = 508 -> 0xe00009fc. Bin 20 + 0 = 20.
    ///         Grid B: Q ~ (-0.006775, -0.006775, 29.75): level 1 gives (0.29966, 0.29966,
    ///         0.4875): dx, dy in (-0.79966, 0.20034), dz in (-0.9875, 0.0125); the score is ~-nz:
    ///         best (1, 1, 0) -> 0 + 2 * (1 + 2 * (1 + 2 * 1)) = 14.
    ///         Grid A: P ~ (-0.0068, -0.0068, 30): (-0.00068, -0.00068, 0.6): u.z = 0.8,
    ///         z from i32(5.9) = 5 (zv = 6.4): dz = -0.9 (marked), 0.1 (score 0): 5, 13, 21, 29.
    /// lane 3: probe 3 (depth 64), ray 3, +z. far: traversal 1 meets nothing above z = 64;
    ///         traversal 4 on t357 (nothing above): no flag. The untraced record: A = 31 << 27 |
    ///         f16(-1.0) & 0x7fff = 0xf8003c00, B = -1 << 17 | 0x3ff = 0xfffe03ff, C = (-1 << 11)
    ///         & 0x0ffff800 = 0x0ffff800. Bin: b3 dword 19 = 77.
    /// lane 4: probe 4 (pixel x 4, depth 2), ray 4, -z: O = (4, 0, 2), |O| = 4.47: near. t355
    ///         has nothing at x = 4; sphere: tsph = sqrt(100 - 19.9996 + 3.9996) + 1.9999 =
    ///         11.165; the retry from z = -9.165 down meets nothing. Traversal 4 on t357 from O:
    ///         back face at z = 1 (tB = 1), front face at z = 0.5 (1.5, or none): back first, and
    ///         1 >= 0.001 - 0.2: v30 = -1, v29 = 1: A = 31 << 27 | 0x8000 | 0x3c00 = 0xf800bc00,
    ///         B = 0xfffe03ff, C = flag 0x10000000 | 0x0ffff800 = 0x1ffff800. Bin 77.
    /// lanes 5..31: beyond the count: nothing (t392[7] names probe 0 ray 7: never read).
    #[test]
    fn rt_screen_probes_far_near_retry_and_miss_rays() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        let kernels = kernels(host).expect("the kernel");

        // BLAS A: geometry 0 a triangle far away, geometry 1 the square kept for -z rays.
        let blas_a = [
            mesh(
                (
                    vec![[100.0, 0.0, 0.0], [101.0, 0.0, 0.0], [100.0, 1.0, 0.0]],
                    vec![0, 1, 2],
                ),
                true,
            ),
            mesh(square(-1.0, 3.0, -3.0, 1.0, 0.0, false), true),
        ];
        // BLAS B: the square kept for +z rays.
        let blas_b = [mesh(square(-3.0, 5.0, -1.0, 3.0, 0.0, true), true)];
        // BLAS N (non-opaque): geometry 0 a triangle at z = 2.5, geometry 1 a far one and the
        // same triangle at z = 3; both kept for -z rays: ((-1,-2), (2,1), (-1,1)).
        let tri = |z: f32| vec![[-1.0, -2.0, z], [2.0, 1.0, z], [-1.0, 1.0, z]];
        let mut g1 = vec![[50.0, 0.0, 3.0], [50.0, 1.0, 3.0], [51.0, 0.0, 3.0]];
        g1.extend(tri(3.0));
        let blas_n = [
            mesh((tri(2.5), vec![0, 1, 2]), false),
            mesh((g1, vec![0, 1, 2, 3, 4, 5]), false),
        ];
        // BLAS T (t357): geometry 0 at z = 1 kept for +z (a back face for -z rays), geometry 1
        // at z = 0.5 kept for -z (a front face).
        let blas_t = [
            mesh(square(-2.0, 6.0, -2.0, 2.0, 1.0, true), true),
            mesh(square(-2.0, 6.0, -2.0, 2.0, 0.5, false), true),
        ];

        let mut mem: Vec<Vec<u8>> = (0..7).map(|_| vec![0u8; 65536]).collect();
        let va: Vec<u64> = mem.iter_mut().map(|m| m.as_mut_ptr() as u64).collect();
        let (va_a, va_b, va_n, va_t, va_near, va_far, va_357) =
            (va[0], va[1], va[2], va[3], va[4], va[5], va[6]);
        let near_inst = [
            instance(1.0, 0x7, 0xff, 0, 0, va_a),
            instance(0.0, 0x123, 0xff, 10, 0, va_n),
        ];
        let far_inst = [
            instance(30.0, 0x55, 0x02, 20, 0, va_b),
            instance(20.0, 0x66, 0x80, 5, 0, va_a),
            instance(25.0, 0x77, 0x01, 30, 0, va_a),
        ];
        let t357_inst = [instance(0.0, 0x9, 0x01, 0, 0, va_t)];

        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        for b in [
            blas_build(va_a, &blas_a),
            blas_build(va_b, &blas_b),
            blas_build(va_n, &blas_n),
            blas_build(va_t, &blas_t),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        for b in [
            tlas_build(va_near, &near_inst),
            tlas_build(va_far, &far_inst),
            tlas_build(va_357, &t357_inst),
        ] {
            assert!(
                rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &b, 1).is_some()
            );
        }
        let near = rt_accel::get_tlas(va_near).unwrap();
        let far = rt_accel::get_tlas(va_far).unwrap();
        let t357 = rt_accel::get_tlas(va_357).unwrap();

        let f = |x: f32| x.to_bits();
        let slot = |probe: u32, ray: u32| probe | ray << 16;
        let up = 4095u32 | 4095 << 13;
        let t391 = buf(host, 16, &[(0, 5 << 27 | 2)], 0);
        let t392 = buf(
            host,
            64,
            &[
                (0, slot(3, 9)),
                (4, slot(3, 9)),
                (8, slot(0, 0)),
                (12, slot(1, 120)),
                (16, slot(2, 2)),
                (20, slot(3, 3)),
                (24, slot(4, 4)),
                (28, slot(0, 7)),
            ],
            0,
        );
        let t346 = buf(
            host,
            4 * 640,
            &[(4 * 248, 0), (4 * 258, up), (4 * 387, up), (4 * 516, 0)],
            0,
        );
        let t380 = buf(
            host,
            12 * 8,
            &[
                (0, 0),
                (4, f(32.0)),
                (8, 0),
                (12, 1 << 26),
                (16, f(4.0)),
                (20, 0),
                (24, 0),
                (28, f(2.0)),
                (32, 0),
                (36, 0),
                (40, f(64.0)),
                (44, 0),
                (48, 4),
                (52, f(2.0)),
                (56, 0),
            ],
            0,
        );
        // The view: 1 / width = 1 / height = 0.125; X = 2 ndc x + 1.75, Y = 0, Z = 1.
        let t16 = buf(
            host,
            288,
            &[
                (0x4c, f(0.125)),
                (0x50, f(0.125)),
                (0x10, f(2.0)),
                (0x18, f(1.75)),
                (0x30, f(1.0)),
            ],
            0,
        );
        // b3: miss bin 77 (dw19), no pull-back (dw25), grid A mark 0xabc (dw29), cap 1000 (dw30, unused),
        // dmax 64 (dw40), t-max 100 (dw41), tolerances 0.1 / 0.2 (dw115, dw123).
        let b3 = buf(
            host,
            512,
            &[
                (0x4c, 77),
                (0x64, 0),
                (0x74, 0xabc),
                (0x78, 1000),
                (0xa0, f(64.0)),
                (0xa4, f(100.0)),
                (0x1cc, f(0.1)),
                (0x1ec, f(0.2)),
            ],
            0,
        );
        let t386 = buf(host, 4 * 640, &[], 0);
        // t12: grid A / cascade level 0 (0, 0, 0, 0.1), z 0.02, one level, 2 x 2 x 8 cells;
        // grid B level 0 (0, 0, -10, 0.25), z 0.5; level 1 (0.3, 0.3, -1, 0.05), z 0.05; two
        // levels, 2 x 2 x 2 cells; R = 10.
        let t12 = buf(
            host,
            2048,
            &[
                (0x408, 2),
                (0x40c, 8),
                (0x4bc, f(0.1)),
                (0x50c, f(0.02)),
                (0x72c, 1),
                (0x58c, 2),
                (0x590, 2),
                (0x63c, f(-10.0)),
                (0x640, f(0.25)),
                (0x690, f(0.5)),
                (0x644, f(0.3)),
                (0x648, f(0.3)),
                (0x64c, f(-1.0)),
                (0x650, f(0.05)),
                (0x6a0, f(0.05)),
                (0x730, 2),
                (0x7c8, f(10.0)),
            ],
            0,
        );
        let t340 = buf(
            host,
            116 * 32,
            &[(116, 0xffc0_0000), (116 * 10, 0x800), (116 * 11, 0x4000)],
            0,
        );
        let u10 = buf(host, 4 * 16, &[], 0);
        let u9 = buf(host, 4 * 64, &[], 0);
        const SENTINEL: u32 = 0xdead_beef;
        let u44 = buf(host, 12 * 640, &[], SENTINEL);
        let u46 = buf(host, 4 * 640, &[], SENTINEL);
        let u42 = buf(host, 4 * 640, &[], SENTINEL);
        let u45 = buf(host, 4 * 128, &[], 0);
        let args = Args {
            n391: 4,
            n392: 16,
            n346: 640,
            n380: 8,
            b16: 288,
            bb3: 512,
            n386: 4 * 640,
            b12: 2048,
            n340: 32,
            n10: 16,
            n9: 64,
            n44: 3 * 640,
            n46: 640,
            n42: 640,
            n45: 128,
            f386: 0,
            formats: [0; 8],
        };
        let (meta_near, meta_far) = (
            near.instance_meta.clone().unwrap(),
            far.instance_meta.clone().unwrap(),
        );
        let bound = Bound {
            tlases: [&near, &far, &t357],
            metas: [&meta_near, &meta_far],
            buffers: [
                &t391, &t392, &t346, &t380, &t16, &b3, &t386, &t12, &t340, &u10, &u9, &u44, &u46,
                &u42, &u45,
            ],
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
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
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

        // (v0, A, B, C, u46) per lane, worked out above.
        let want = [
            (0usize, 0xfbff_4a00u32, 0x0002_0001u32, 0xe000_09ffu32, 0u32),
            (248, 0xfbff_4200, 0x0000_9001, 0xd000_09ff, 0xc00b),
            (258, 0xf901_4f00, 0x0000_0000, 0xe000_09fc, 0),
            (387, 0xf800_3c00, 0xfffe_03ff, 0x0fff_f800, 0),
            (516, 0xf800_bc00, 0xfffe_03ff, 0x1fff_f800, 0),
        ];
        let mut failures = Vec::new();
        for (lane, &(v0, a, b, c, d)) in want.iter().enumerate() {
            let got = (
                dword(&u44, 3 * v0),
                dword(&u44, 3 * v0 + 1),
                dword(&u44, 3 * v0 + 2),
                dword(&u46, v0),
            );
            if got != (a, b, c, d) {
                failures.push(format!("lane {lane} (ray {v0}): got A {:#010x} B {:#010x} C {:#010x} u46 {:#x}, want A {a:#010x} B {b:#010x} C {c:#010x} u46 {d:#x}", got.0, got.1, got.2, got.3));
            }
        }
        // Nothing else of u44 / u46 written (lanes beyond the count, slots of no lane).
        for i in 0..640usize {
            if want.iter().any(|w| w.0 == i) {
                continue;
            }
            if (0..3).any(|k| dword(&u44, 3 * i + k) != SENTINEL) || dword(&u46, i) != SENTINEL {
                failures.push(format!("ray {i}: a record written by no lane"));
            }
        }
        // Bins: lane 0 -> 6, lane 2 -> 20, lanes 3, 4 -> 77; lane 1's bin is 0xffff (no store).
        for i in 0..640usize {
            let want_bin = match i {
                0 => 6,
                258 => 20,
                387 | 516 => 77,
                _ => SENTINEL,
            };
            if dword(&u42, i) != want_bin {
                failures.push(format!(
                    "u42[{i}] = {:#x}, want {want_bin:#x}",
                    dword(&u42, i)
                ));
            }
        }
        for i in 0..128usize {
            let want_n = match i {
                6 | 20 => 1,
                77 => 2,
                _ => 0,
            };
            if dword(&u45, i) != want_n {
                failures.push(format!("u45[{i}] = {}, want {want_n}", dword(&u45, i)));
            }
        }
        for i in 0..16usize {
            let want_m = if [1, 14, 15].contains(&i) { 64 } else { 0 };
            if dword(&u10, i) != want_m {
                failures.push(format!("u10[{i}] = {}, want {want_m}", dword(&u10, i)));
            }
        }
        for i in 0..64usize {
            let want_m = if [4, 12, 20, 28, 5, 13, 21, 29].contains(&i) {
                0xabc
            } else {
                0
            };
            if dword(&u9, i) != want_m {
                failures.push(format!("u9[{i}] = {:#x}, want {want_m:#x}", dword(&u9, i)));
            }
        }
        // The counters: 5 lanes, 5 rays; far 2 (lanes 0, 3), hit 1; near 3 (1, 2, 4), hit 1;
        // retries 2 (2, 4), hit 1; t357 for missed rays 2 (3, 4), flag 1; for near hits 1, flag 1;
        // non-opaque candidates 2 (lane 1), none committed; grid A marks 8, grid B marks 3.
        let want_counts = [5, 5, 2, 1, 3, 1, 2, 1, 2, 1, 1, 1, 2, 0, 8, 3];
        if counted != want_counts {
            failures.push(format!("counters {counted:?}, want {want_counts:?}"));
        }
        for v in [va_a, va_b, va_n, va_t, va_near, va_far, va_357] {
            rt_accel::mapping_replaced(v as usize, 64);
        }
        drop(mem);
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
