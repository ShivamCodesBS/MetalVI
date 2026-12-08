//! `XH_GPU_RT=metal`: the title's `CS_TraceShadowRays_Checkerboard`
//! (559d9f0184e15fe3) as a hand-written Metal kernel on the host's own ray
//! structures (`rt_accel`). The kernel is `rt_shadow_rays.metal`; what it
//! was written from is `analysis/decoded/work-rt/559d9f01-part1.md` and
//! `-part2.md`. This file finds the title's resources for it (the two
//! tables of the program's root signature, by the offsets the program
//! itself loads them from) and dispatches it in the title's place.
//!
//! The program shades nothing: per record of a tile list (an 8 x 8 pixel
//! tile and one light) it traces one shadow ray a pixel of the frame's
//! checkerboard half, and writes the tile's or the pixels' shadow values
//! and the lists the mask programs after it read.

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLanguageVersion, MTLLibrary, MTLPixelFormat, MTLResourceUsage, MTLSamplerAddressMode,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState, MTLTexture,
};

use super::draw::table;
use super::exec::Run;
use super::heaps::{self, Use};
use super::record::DrawCall;
use super::rt_accel;
use super::rt_common::{buffer, is_depth, is_sint, is_stencil, is_uint, peek, texture};
use super::{Buffer, Host, Texture};

pub(super) const HASH: &str = "559d9f0184e15fe3";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_shadow_rays.metal")
);

/// The kernel's group: the console's wave of 32 as 4 x 8 threads.
const GROUP: [u32; 3] = [4, 8, 1];

struct Kernels {
    /// The depth view a color texture; a depth texture.
    variants: [Retained<ProtocolObject<dyn MTLComputePipelineState>>; 2],
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    /// Eight counters the kernel adds to (see the kernel's `stats`).
    stats: Buffer,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

fn compile(
    host: &Host,
    depth_texture: bool,
) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    opts.setMathMode(objc2_metal::MTLMathMode::Safe);
    // (`XH_GPU_RT_FASTMATH=1`: fast math and the text `rt_common::fast_source` makes; off: as here.)
    let (mode, source) = super::rt_common::prepare(SOURCE);
    opts.setMathMode(mode);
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
                "[xhost] rt-metal: the checkerboard shadow kernel does not compile: {}",
                e.localizedDescription()
            );
            return None;
        }
    };
    let func = lib.newFunctionWithName(&NSString::from_str("cs_trace_shadow_rays_checkerboard"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the checkerboard shadow kernel: {}",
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
            // The title's sampler 7 as the program builds it (0x930-0x944): repeating, bilinear.
            let d = MTLSamplerDescriptor::new();
            d.setSAddressMode(MTLSamplerAddressMode::Repeat);
            d.setTAddressMode(MTLSamplerAddressMode::Repeat);
            d.setMinFilter(MTLSamplerMinMagFilter::Linear);
            d.setMagFilter(MTLSamplerMinMagFilter::Linear);
            d.setMipFilter(MTLSamplerMipFilter::Linear);
            let sampler = host.device.newSamplerStateWithDescriptor(&d)?;
            let stats = super::Shared(host.device.newBufferWithLength_options(
                64,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )?);
            Some(Kernels {
                variants: [compile(host, false)?, compile(host, true)?],
                sampler,
                stats,
            })
        })
        .as_ref()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Args {
    stencil_in_x: u32,
    pad: [u32; 3],
}

pub(crate) static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    let host = run.host;
    let kernels = kernels(host).ok_or("checkerboard shadows: the kernel is not there")?;
    let root = record.root();
    let t0 = table(root, 0).ok_or("checkerboard shadows: no root table 0")?;
    let t1 = table(root, 1).ok_or("checkerboard shadows: no root table 1")?;
    let heap = record.state.heaps[0];
    // (A descriptor is 8 dwords of the table: the offsets are the program's own, in dwords.)
    let h0 = |dword: u64| t0 + dword * 4;
    let h1 = |dword: u64| t1 + dword * 4;

    let tlas_va = rt_accel::tlas_va_from_handle(h1(24))
        .ok_or("checkerboard shadows: no top level's address")?;
    let tlas = rt_accel::get_tlas(tlas_va)
        .ok_or("checkerboard shadows: the top level is not built yet")?;

    macro_rules! tex {
        ($handle:expr, $what:literal) => {
            texture(run, heap, $handle)
                .ok_or(concat!("checkerboard shadows: no texture ", $what))?
        };
    }
    macro_rules! buf {
        ($handle:expr, $least:expr, $writes:expr, $what:literal) => {
            buffer(run, $handle, $least, $writes)
                .ok_or(concat!("checkerboard shadows: no buffer ", $what))?
        };
    }
    let t116 = tex!(h0(1168), "t116 (normal)");
    let t115 = tex!(h0(584), "t115 (material)");
    let t118 = tex!(h0(1000), "t118");
    let t119 = tex!(h0(1264), "t119");
    let t117 = tex!(h0(752), "t117");
    let t122 = tex!(h0(872), "t122");
    let t128 = tex!(h0(368), "t128 (detail)");
    let t59 = tex!(h0(880), "t59 (depth)");
    let t120 = tex!(h0(432), "t120 (stencil)");
    let u43 = tex!(h1(80), "u43");
    let u44 = tex!(h1(88), "u44");
    let u38 = tex!(h1(96), "u38");
    for t in [&t116, &t115, &t118, &t119, &t117, &t122, &t128] {
        let f = t.pixelFormat();
        if is_uint(f) || is_sint(f) || is_depth(f) {
            return Err("checkerboard shadows: a surface texture that is no float texture");
        }
    }
    let depth_format = t59.pixelFormat();
    if is_uint(depth_format) || is_sint(depth_format) {
        return Err("checkerboard shadows: the depth view is an integer texture");
    }
    let stencil_format = t120.pixelFormat();
    if !is_uint(stencil_format) {
        return Err("checkerboard shadows: the stencil view is no unsigned integer texture");
    }
    for t in [&u43, &u44, &u38] {
        if !is_uint(t.pixelFormat()) {
            return Err(
                "checkerboard shadows: an output image that is no unsigned integer texture",
            );
        }
    }

    let u49 = buf!(h1(56), 8, false, "u49 (tile list)");
    let t16 = buf!(h1(32), 288, false, "t16 (view)");
    let t13 = buf!(h0(192), 2048, false, "t13 (frame)");
    let t22 = buf!(h0(0), 136, false, "t22 (light profiles)");
    let t47 = buf!(h0(216), 512, false, "t47 (lights)");
    let t124 = buf!(h0(104), 4, false, "t124");
    let t125 = buf!(h0(248), 32, false, "t125");
    let t7 = buf!(h0(336), 48, false, "t7 (objects)");
    let t64 = buf!(h0(56), 32, false, "t64");
    let b6 = buf!(h0(1392), 96, false, "b6");
    let b0 = buf!(h1(112), 208, false, "b0");
    let b5 = buf!(h0(1424), 200, false, "b5");
    let t72 = buf!(h1(16), 8, false, "t72");
    let u31 = buf!(h1(40), 20, true, "u31 (counters)");
    let u48 = buf!(h1(48), 12, true, "u48 (tile records)");

    let (encoder, call) = run.native_pass_shared(record)?;
    note_call(
        record,
        &call,
        heaps::buffer_range(h1(40)),
        heaps::buffer_range(h1(56)),
    );
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    let bound = Bound {
        tlas: &tlas,
        buffers: [
            &u49, &t16, &t13, &t22, &t47, &t124, &t125, &t7, &t64, &b6, &b0, &b5, &t72, &u31, &u48,
        ],
        textures: [
            &t116, &t115, &t118, &t119, &t117, &t122, &t128, &t59, &t120, &u43, &u44, &u38,
        ],
    };
    encode(&encoder, kernels, &bound);
    call.dispatch(&encoder, GROUP);
    run.end_native_pass(super::exec::SCOPE_ALL);
    DISPATCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// How the title issued its last dispatch of the program and what its inputs held on the CPU's
/// side then (the GPU may be a frame ahead of that): for the `rt-metal` line. And the most
/// groups any dispatch named.
static LAST_CALL: std::sync::Mutex<(String, u32)> = std::sync::Mutex::new((String::new(), 0));

fn note_call(
    record: &DrawCall<'_>,
    call: &super::draw::NativeCall,
    counters: Option<(u64, u64)>,
    tiles: Option<(u64, u64)>,
) {
    use super::draw::NativeCall;
    use super::record::Call;
    let mut most = 0u32;
    let mut text = match call {
        NativeCall::Groups(list, threads) => {
            most = list.iter().map(|g| g[0]).max().unwrap_or(0);
            format!(
                "{} {:?}{}",
                if matches!(record.call, Call::Indirect { .. }) {
                    "indirect, read on the CPU:"
                } else {
                    "direct:"
                },
                list,
                if *threads { " (threads)" } else { "" }
            )
        }
        NativeCall::Indirect { commands, .. } => {
            format!("indirect, bounded on the GPU: {commands} record(s)")
        }
    };
    if let Call::Indirect {
        arguments,
        count,
        max,
        stride,
        ..
    } = record.call
    {
        let mut a = [0u32; 3];
        let seen = peek(arguments, &mut a);
        let mut c = [0u32; 1];
        let counted = count != 0 && peek(count, &mut c);
        text.push_str(&format!(
            "; arguments at {arguments:#x} (max {max}, stride {stride}) hold {}{}",
            if seen {
                format!("{a:?}")
            } else {
                "nothing readable".to_owned()
            },
            if counted {
                format!(", count {}", c[0])
            } else {
                String::new()
            }
        ));
        if seen {
            most = most.max(a[0]);
        }
    }
    if let Some((at, len)) = counters {
        let mut w = [0u32; 5];
        if peek(at, &mut w) {
            text.push_str(&format!(
                "; u31 ({len} bytes) = [{}, {}, {}, {:#x}, {}]",
                w[0], w[1], w[2], w[3], w[4]
            ));
        }
    }
    if let Some((at, len)) = tiles {
        let mut w = [0u32; 4];
        if peek(at, &mut w) {
            text.push_str(&format!(
                "; u49 ({len} bytes) begins {:#x} {:#x} {:#x} {:#x}",
                w[0], w[1], w[2], w[3]
            ));
        }
    }
    let mut last = LAST_CALL.lock().unwrap_or_else(|e| e.into_inner());
    last.1 = last.1.max(most);
    last.0 = text;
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
    // SAFETY: the buffer holds eight words; the GPU may be adding to them (a count read a little early).
    let w: [u32; 8] = unsafe {
        k.stats
            .contents()
            .as_ptr()
            .cast::<[u32; 8]>()
            .read_volatile()
    };
    let (last, most) = LAST_CALL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    format!(
        "most groups in a call={most}; last call {last}; dispatches={} pixels_in_view={} rays={} occluded={} light_traces_nothing={} facing_away={} tiles_per_pixel={} tiles_one_value={} tiles_already_per_pixel={}",
        DISPATCHES.load(Ordering::Relaxed),
        w[0],
        w[1],
        w[2],
        w[3],
        w[4],
        w[5],
        w[6],
        w[7]
    )
}

/// What the kernel is given, in the order of its arguments.
struct Bound<'a> {
    tlas: &'a rt_accel::RtTlasEntry,
    /// u49, t16, t13, t22, t47, t124, t125, t7, t64, b6, b0, b5, t72, u31, u48: buffer and offset.
    buffers: [&'a (Buffer, usize); 15],
    /// t116, t115, t118, t119, t117, t122, t128, t59, t120, u43, u44, u38.
    textures: [&'a Texture; 12],
}

/// Sets the kernel and everything it reads and writes on `encoder`.
fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernels: &Kernels,
    bound: &Bound<'_>,
) {
    let args = Args {
        stencil_in_x: u32::from(is_stencil(bound.textures[8].pixelFormat())),
        pad: [0; 3],
    };
    encoder.setComputePipelineState(
        &kernels.variants[usize::from(is_depth(bound.textures[7].pixelFormat()))],
    );
    // SAFETY: every buffer is bound at an offset inside it; the arguments are copied.
    unsafe {
        encoder.setAccelerationStructure_atBufferIndex(Some(&bound.tlas.accel), 0);
        for (index, (b, offset)) in bound.buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(b), *offset, index + 1);
        }
        encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of::<Args>(), 16);
        encoder.setBuffer_offset_atIndex(Some(&kernels.stats), 0, 17);
        for (index, t) in bound.textures.into_iter().enumerate() {
            encoder.setTexture_atIndex(Some(t), index);
        }
        encoder.setSamplerState_atIndex(Some(&kernels.sampler), 0);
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
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLOrigin, MTLRegion,
        MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
    };

    /// The kernel is Metal: both variants compile and make pipelines on this machine's GPU.
    #[test]
    fn rt_shadow_rays_kernel_compiles() {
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

    const SIDE: usize = 8;

    fn tex(host: &Host, format: MTLPixelFormat, texel: &[u8]) -> Texture {
        // SAFETY: a plain 2D texture.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, SIDE, SIDE, false,
            )
        };
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = host.device.newTextureWithDescriptor(&d).expect("a texture");
        let bytes: Vec<u8> = texel
            .iter()
            .copied()
            .cycle()
            .take(texel.len() * SIDE * SIDE)
            .collect();
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: SIDE,
                height: SIDE,
                depth: 1,
            },
        };
        // SAFETY: whole rows of the texel's size.
        unsafe {
            t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                all,
                0,
                NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                texel.len() * SIDE,
            )
        };
        Shared(t)
    }

    fn words(t: &Texture) -> Vec<u32> {
        let mut out = vec![0u32; SIDE * SIDE];
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: SIDE,
                height: SIDE,
                depth: 1,
            },
        };
        // SAFETY: an R32Uint texture of SIDE x SIDE.
        unsafe {
            t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                SIDE * 4,
                all,
                0,
            )
        };
        out
    }

    fn buf(host: &Host, bytes: usize, set: &[(usize, u32)]) -> (Buffer, usize) {
        let b = host
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        for &(at, word) in set {
            // SAFETY: inside the buffer (the callers' offsets are below its length).
            unsafe {
                b.contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<u32>()
                    .write_unaligned(word)
            };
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

    /// Half floats the test's light needs: 1.0, 1000.0, 2000.0.
    const HALF_1: u32 = 0x3c00;
    const HALF_1000: u32 = 0x63d0;
    const HALF_2000: u32 = 0x67d0;

    /// One tile of 8 x 8 pixels on the plane z = 1 (x and y from -1 to 1), a light at
    /// (0, 0, 6), and a square at z = 2 over x < 0: the rays of the tile's left half meet it.
    /// `clockwise`: the square's triangles run clockwise seen from the rays' origins (x right,
    /// y up, looking along +z), which is the face the title's loop keeps; the other winding is
    /// culled, unless the instance turns culling off (`flags` 1).
    fn run_tile(clockwise: bool, flags: u32) -> (Vec<u32>, Vec<u32>, [u32; 5]) {
        let host = crate::metal::test_host().expect("a Metal device");
        let kernels = kernels(host).expect("the kernel");
        let verts: [[f32; 3]; 4] = [
            [-2.0, -2.0, 2.0],
            [-2.0, 2.0, 2.0],
            [0.0, 2.0, 2.0],
            [0.0, -2.0, 2.0],
        ];
        // (bottom left, top left, top right), (bottom left, top right, bottom right): clockwise.
        let indices: [u32; 6] = if clockwise {
            [0, 1, 2, 0, 2, 3]
        } else {
            [0, 2, 1, 0, 3, 2]
        };
        let mut blas_mem = vec![0u8; 65536];
        let mut tlas_mem = vec![0u8; 65536];
        let (blas_va, tlas_va) = (blas_mem.as_mut_ptr() as u64, tlas_mem.as_mut_ptr() as u64);
        let blas = RtBuild {
            dest_va: blas_va,
            source_va: 0,
            kind: 1,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: 0,
            instance_ptrs: Vec::new(),
            geometries: vec![RtGeometrySpec {
                kind: 0,
                flags: 1,
                transform_va: 0,
                index_format: 42,
                vertex_format: 6,
                index_count: 6,
                vertex_count: 4,
                index_va: indices.as_ptr() as u64,
                vertex_va: verts.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };
        let mut inst = [0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
            .iter()
            .enumerate()
        {
            inst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&0x8000_0001u32.to_le_bytes()); // mask 0x80: one of the two bits the loop takes
        inst[52..56].copy_from_slice(&(flags << 24).to_le_bytes());
        inst[56..64].copy_from_slice(&blas_va.to_le_bytes());
        let top = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: inst.as_ptr() as u64,
            instance_ptrs: Vec::new(),
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };
        let cmd = host.queue.commandBuffer().unwrap();
        let mut views = Views::default();
        let mut scratch = Vec::new();
        assert!(
            rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &blas, 1).is_some()
        );
        assert!(rt_accel::encode_build_on(host, &cmd, &mut views, &mut scratch, &top, 1).is_some());
        let tlas = rt_accel::get_tlas(tlas_va).unwrap();

        // The surface: normal (0, 0, 1) nearly (12-bit halves 0x800, 0x800: bytes 0x00, 0x08, 0x80 in y, z, w),
        // material 0, no object (id 0xffff), depth 0, stencil 0.
        let t116 = tex(host, MTLPixelFormat::RGBA8Unorm, &[0, 0x00, 0x08, 0x80]);
        let t115 = tex(host, MTLPixelFormat::RGBA8Unorm, &[0, 0, 0, 0]);
        let t118 = tex(host, MTLPixelFormat::RGBA8Unorm, &[0, 0, 255, 255]);
        let zero = tex(host, MTLPixelFormat::RGBA8Unorm, &[0, 0, 0, 0]);
        let t59 = tex(host, MTLPixelFormat::R32Float, &0.0f32.to_le_bytes());
        let t120 = tex(host, MTLPixelFormat::RG8Uint, &[0, 0]);
        // (Outputs start as 7: a texel the kernel does not write keeps it.)
        let u43 = tex(host, MTLPixelFormat::R32Uint, &7u32.to_le_bytes());
        let u44 = tex(host, MTLPixelFormat::R32Uint, &7u32.to_le_bytes());
        let u38 = tex(host, MTLPixelFormat::R32Uint, &7u32.to_le_bytes());

        let f = |x: f32| x.to_bits();
        // The tile list: previous value 255, tile (0, 0), light 0, bit 31 set.
        let u49 = buf(host, 16, &[(0, 255), (4, 0x8000_0000)]);
        // The view: position = (ndc x, ndc y, 1) / (1 - depth); 8 x 8 pixels.
        let t16 = buf(
            host,
            288,
            &[
                (0x08, f(1.0)),
                (0x0c, f(0.0)),
                (0x10, f(1.0)),
                (0x20, f(1.0)),
                (0x30, f(1.0)),
                (0x44, f(8.0)),
                (0x48, f(8.0)),
                (0x4c, f(0.125)),
                (0x50, f(0.125)),
            ],
        );
        let t13 = buf(host, 2048, &[]);
        let t22 = buf(host, 512 * 136, &[]);
        // The light: at (0, 0, 6); no profile (0x1ff); an offset direction of (1, 0, 0) times 0;
        // traces (dword 6 bit 28); its fade far away (1000 to 2000); no box.
        let t47 = buf(
            host,
            512,
            &[
                (8, f(6.0)),
                (16, 0x3fe00),
                (20, HALF_1),
                (24, 0x1000_0000),
                (0x88, HALF_1000 | HALF_2000 << 16),
            ],
        );
        let small = buf(host, 4096, &[]);
        // b5: depth scale 1 (dword 48), 8 bits a pixel (dword 34 bit 0 clear), 1,000 slots, 16 slots a row.
        let b5 = buf(
            host,
            256,
            &[(0xc0, f(1.0)), (0x88, 0), (0x54, 1000), (0x50, 16)],
        );
        // u31: [3] the variance above which a tile is kept pixel by pixel.
        let u31 = buf(host, 64, &[(12, f(0.01))]);
        let u48 = buf(host, 1200, &[]);

        let bound = Bound {
            tlas: &tlas,
            buffers: [
                &u49, &t16, &t13, &t22, &t47, &small, &small, &small, &small, &small, &small, &b5,
                &small, &u31, &u48,
            ],
            textures: [
                &t116, &t115, &t118, &zero, &zero, &zero, &zero, &t59, &t120, &u43, &u44, &u38,
            ],
        };
        let before: [u32; 8] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; 8]>()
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
                width: GROUP[0] as usize,
                height: GROUP[1] as usize,
                depth: 1,
            },
        );
        encoder.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);
        let counters = std::array::from_fn(|i| dword(&u31, i));
        let after: [u32; 8] = unsafe {
            kernels
                .stats
                .contents()
                .as_ptr()
                .cast::<[u32; 8]>()
                .read_volatile()
        };
        // (The kernel's counters, the run's collector: 32 pixels in view and 32 rays more, and one tile.)
        assert_eq!(after[0] - before[0], 32, "pixels in view counted");
        assert_eq!(after[1] - before[1], 32, "rays counted");
        assert_eq!(
            (after[5] - before[5]) + (after[6] - before[6]) + (after[7] - before[7]),
            1,
            "one tile counted"
        );
        rt_accel::mapping_replaced(tlas_va as usize, 64);
        rt_accel::mapping_replaced(blas_va as usize, 64);
        (words(&u43), words(&u38), counters)
    }

    /// The pixel a thread takes in frame 0: of each horizontal pair, the one of the row's parity.
    fn traced(x: usize, y: usize) -> bool {
        x & 1 == y & 1
    }

    #[test]
    fn rt_shadow_rays_a_half_shadowed_tile_is_kept_pixel_by_pixel() {
        if crate::metal::test_host().is_none() {
            return;
        }
        for (clockwise, flags) in [(true, 0), (false, 1)] {
            let (pixels, tiles, counters) = run_tile(clockwise, flags);
            // The tile's variance (a half at 0, a half at 1) is over the limit: it takes slot 0
            // of the per-pixel image and says so in the tile image (256 + slot).
            assert_eq!(counters[0], 1, "one tile slot taken");
            assert_eq!(
                counters[4], 0,
                "no ray tile record (the tile list said bit 31)"
            );
            assert_eq!(tiles[0], 256, "the tile image names slot 0");
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let want = if !traced(x, y) {
                        7
                    } else if x < 4 {
                        0
                    } else {
                        255
                    };
                    assert_eq!(
                        pixels[y * SIDE + x],
                        want,
                        "clockwise {clockwise} flags {flags}: pixel ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn rt_shadow_rays_a_culled_face_shadows_nothing_and_the_tile_is_one_value() {
        if crate::metal::test_host().is_none() {
            return;
        }
        // The square wound the other way with culling on: no ray meets it.
        let (pixels, tiles, counters) = run_tile(false, 0);
        assert_eq!(counters[0], 0, "no tile slot taken");
        assert_eq!(tiles[0], 255, "the tile is lit as a whole");
        assert!(
            pixels.iter().all(|p| *p == 7),
            "no pixel written: {pixels:?}"
        );
    }
}
