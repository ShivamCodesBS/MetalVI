//! `XH_GPU_RT=metal`: the title's `CS_RaytraceShadows_Mixed` (0873f80dd84a3c5c) as a
//! hand-written Metal kernel on the host's own ray structures. The kernel is
//! `rt_reflection_shadows.metal`; what it was written from is
//! `analysis/decoded/work-rt/0873f80d.md`. This file finds the title's resources for it and
//! dispatches it in the title's place.
//!
//! The program shadows the points REFLECTION rays reached: per listed pixel one ray from that
//! point against the light, over one or two top levels; a stopped ray sets the sign bit of the
//! reflection's distance in u40.

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLanguageVersion, MTLLibrary, MTLResourceOptions, MTLResourceUsage, MTLTexture,
};

use super::draw::table;
use super::exec::Run;
use super::heaps;
use super::record::{DrawCall, RootArgument};
use super::rt_accel::{self, RtTlasEntry};
use super::rt_common::{buffer, is_depth, is_sint, is_uint, texture};
use super::{Buffer, Host, Shared, Texture};

pub(super) const HASH: &str = "0873f80dd84a3c5c";

const SOURCE: &str = concat!(
    include_str!("rt_common.metal"),
    include_str!("rt_reflection_shadows.metal")
);

/// The kernel's group: the console's wave of 32 along x.
const GROUP: [u32; 3] = [32, 1, 1];

struct Kernel {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Three counters the kernel adds to (see the kernel's `stats`).
    stats: Buffer,
}

unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

fn compile(host: &Host) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    opts.setMathMode(objc2_metal::MTLMathMode::Safe);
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
                "[xhost] rt-metal: the reflection shadow kernel does not compile: {}",
                e.localizedDescription()
            );
            return None;
        }
    };
    let func = lib.newFunctionWithName(&NSString::from_str("cs_raytrace_shadows_mixed"))?;
    match host.device.newComputePipelineStateWithFunction_error(&func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "[xhost] rt-metal: no pipeline of the reflection shadow kernel: {}",
                e.localizedDescription()
            );
            None
        }
    }
}

fn kernel(host: &Host) -> Option<&'static Kernel> {
    static CACHE: OnceLock<Option<Kernel>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let stats = Shared(
                host.device
                    .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)?,
            );
            Some(Kernel {
                pipeline: compile(host)?,
                stats,
            })
        })
        .as_ref()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Args {
    constants: [u32; 4],
    has_a: u32,
    has_b: u32,
    u40_words: u32,
    pad: u32,
}

pub(crate) static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// For the `[xhost] rt-metal` line: the kernel's own counters since the start.
pub(super) fn stats_line() -> String {
    let Some(host) = super::host() else {
        return String::new();
    };
    let Some(k) = kernel(host) else {
        return "no kernel".to_owned();
    };
    // SAFETY: the buffer holds 16 words; the GPU may be adding to them.
    let w: [u32; 3] = unsafe {
        k.stats
            .contents()
            .as_ptr()
            .cast::<[u32; 3]>()
            .read_volatile()
    };
    format!(
        "dispatches={} pixels_listed={} rays={} stopped={}",
        DISPATCHES.load(Ordering::Relaxed),
        w[0],
        w[1],
        w[2]
    )
}

/// What the kernel is given, in the order of its arguments.
struct Bound<'a> {
    /// t354 (loop 1) and t355 (loops 2 and 3), where built.
    scene_a: Option<&'a RtTlasEntry>,
    scene_b: Option<&'a RtTlasEntry>,
    /// t405, t408, u40, b17, b20, t16, t10: buffer and offset.
    buffers: [&'a (Buffer, usize); 7],
    u40_bytes: usize,
    /// t330, t331.
    textures: [&'a Texture; 2],
    constants: [u32; 4],
}

/// Sets the kernel and everything it reads and writes on `encoder`. False (nothing set) when
/// neither top level is built: no ray would be stopped and the program stores nothing.
fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernel: &Kernel,
    bound: &Bound<'_>,
) -> bool {
    let Some(any) = bound.scene_a.or(bound.scene_b) else {
        return false;
    };
    let args = Args {
        constants: bound.constants,
        has_a: u32::from(bound.scene_a.is_some() && !super::rt_tracers::rt_test("refl_lit")),
        has_b: u32::from(bound.scene_b.is_some() && !super::rt_tracers::rt_test("refl_lit")),
        u40_words: (bound.u40_bytes / 4) as u32,
        pad: 0,
    };
    encoder.setComputePipelineState(&kernel.pipeline);
    // SAFETY: every buffer is bound at an offset inside it; the arguments are copied.
    unsafe {
        for (index, scene) in [bound.scene_a.unwrap_or(any), bound.scene_b.unwrap_or(any)]
            .into_iter()
            .enumerate()
        {
            encoder.setAccelerationStructure_atBufferIndex(Some(&scene.accel), index);
            scene.use_blases(encoder);
        }
        for (index, (b, offset)) in bound.buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(b), *offset, index + 2);
        }
        encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of::<Args>(), 9);
        encoder.setBuffer_offset_atIndex(Some(&kernel.stats), 0, 10);
        for (index, t) in bound.textures.into_iter().enumerate() {
            encoder.setTexture_atIndex(Some(t), index);
        }
    }
    true
}

/// The title's dispatch of the program, run as the kernel.
pub(super) fn dispatch(run: &mut Run<'_>, record: &DrawCall<'_>) -> Result<(), &'static str> {
    let host = run.host;
    let kernel = kernel(host).ok_or("reflection shadows: the kernel is not there")?;
    let root = record.root();
    let t0 = table(root, 0).ok_or("reflection shadows: no root table 0")?;
    let t1 = table(root, 1).ok_or("reflection shadows: no root table 1")?;
    let constants = match root.0.get(2) {
        Some(RootArgument::Constants(w)) if w.len() >= 4 => [w[0], w[1], w[2], w[3]],
        _ => return Err("reflection shadows: no root constants"),
    };
    let heap = record.state.heaps[0];
    let h0 = |dword: u64| t0 + dword * 4;
    let h1 = |dword: u64| t1 + dword * 4;

    let scene_a = rt_accel::tlas_va_from_handle(h1(32)).and_then(rt_accel::get_tlas);
    let scene_b = rt_accel::tlas_va_from_handle(h1(8)).and_then(rt_accel::get_tlas);

    let t330 = texture(run, heap, h1(48)).ok_or("reflection shadows: no texture t330")?;
    let t331 = texture(run, heap, h1(56)).ok_or("reflection shadows: no texture t331")?;
    if !is_uint(t330.pixelFormat()) {
        return Err("reflection shadows: t330 is no unsigned integer texture");
    }
    let depth = t331.pixelFormat();
    if is_uint(depth) || is_sint(depth) || is_depth(depth) {
        return Err("reflection shadows: t331 is no float color texture");
    }
    macro_rules! buf {
        ($handle:expr, $least:expr, $writes:expr, $what:literal) => {
            buffer(run, $handle, $least, $writes)
                .ok_or(concat!("reflection shadows: no buffer ", $what))?
        };
    }
    let t405 = buf!(h1(16), 4, false, "t405 (list entries)");
    let t408 = buf!(h1(24), 4, false, "t408 (pixels)");
    let u40_bytes = heaps::buffer_range(h1(64)).map_or(0, |(_, len)| len as usize);
    let u40 = buf!(h1(64), 4, true, "u40 (distances)");
    let b17 = buf!(h0(1032), 560, false, "b17");
    let b20 = buf!(h1(72), 656, false, "b20");
    let t16 = buf!(h1(40), 288, false, "t16 (view)");
    let t10 = buf!(h1(0), 340, false, "t10 (light)");

    let (encoder, call) = run.native_pass_shared(record)?;
    if call.is_empty() {
        run.end_native_pass(0);
        return Ok(());
    }
    let bound = Bound {
        scene_a: scene_a.as_deref(),
        scene_b: scene_b.as_deref(),
        buffers: [&t405, &t408, &u40, &b17, &b20, &t16, &t10],
        u40_bytes,
        textures: [&t330, &t331],
        constants,
    };
    let dirty = if encode(&encoder, kernel, &bound) {
        call.dispatch(&encoder, GROUP);
        super::exec::SCOPE_BUFFERS
    } else {
        0
    };
    run.end_native_pass(dirty);
    DISPATCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::buffers::Views;
    use crate::metal::rt_accel::{RtBuild, RtGeometrySpec};
    use objc2_metal::{
        MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLOrigin, MTLPixelFormat, MTLRegion,
        MTLSize, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
    };

    #[test]
    fn rt_reflection_shadows_kernel_compiles() {
        let Some(host) = crate::metal::test_host() else {
            return;
        };
        assert!(compile(host).is_some(), "the kernel does not compile");
    }

    const SIDE: usize = 8;

    fn tex(host: &Host, format: MTLPixelFormat, texel: &[u8]) -> Texture {
        // SAFETY: a plain 2D texture.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, SIDE, SIDE, false,
            )
        };
        d.setUsage(MTLTextureUsage::ShaderRead);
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

    fn buf(host: &Host, bytes: usize, set: &[(usize, u32)]) -> (Buffer, usize) {
        let b = host
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .expect("a buffer");
        for &(at, word) in set {
            // SAFETY: inside the buffer.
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

    /// A square at z = 5 over x from `x0` to `x1` (y from -4 to 4), wound clockwise seen from
    /// below it (x right, y up, looking along +z), as one instance of mask `mask`: its top level.
    fn square(
        host: &Host,
        mem: &mut (Vec<u8>, Vec<u8>, Vec<[f32; 3]>, Vec<u32>, Vec<u8>),
        x0: f32,
        x1: f32,
        mask: u32,
    ) -> std::sync::Arc<RtTlasEntry> {
        mem.2 = vec![
            [x0, -4.0, 5.0],
            [x0, 4.0, 5.0],
            [x1, 4.0, 5.0],
            [x1, -4.0, 5.0],
        ];
        mem.3 = vec![0, 1, 2, 0, 2, 3];
        let (blas_va, tlas_va) = (mem.0.as_mut_ptr() as u64, mem.1.as_mut_ptr() as u64);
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
                index_va: mem.3.as_ptr() as u64,
                vertex_va: mem.2.as_ptr() as u64,
                vertex_stride: 12,
            }],
            postbuild: Vec::new(),
        };
        mem.4 = vec![0u8; 64];
        for (i, f) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
            .iter()
            .enumerate()
        {
            mem.4[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        mem.4[48..52].copy_from_slice(&(mask << 24 | 1).to_le_bytes());
        mem.4[56..64].copy_from_slice(&blas_va.to_le_bytes());
        let top = RtBuild {
            dest_va: tlas_va,
            source_va: 0,
            kind: 0,
            flags: 0,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_va: mem.4.as_ptr() as u64,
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
        cmd.commit();
        cmd.waitUntilCompleted();
        rt_accel::get_tlas(tlas_va).unwrap()
    }

    /// Two listed pixels of row 3 of an 8 x 8 view, (2, 3) and (5, 3), on the plane z = 1 (the
    /// view ray is (ndc x, ndc y, 1), depth 1), normal (0, 0, 1) nearly, reflection distance 2:
    /// the reflected ray goes back down and out, so the points reached are near
    /// (-1.07, 0.36, -0.86) and (+1.07, 0.36, -0.86) (ndc x = -0.375 and +0.375: the view
    /// direction (-0.349, 0.116, 0.930) reflected about +z, times 2, from (-0.375, 0.125, 1)).
    /// The light's direction word is (0, 0, -1): the rays go along +z, from 0.02 to 100.
    /// t355 (loops 2 and 3, mask 0x40) has a square over x < 0, t354 (loop 1, mask 0x80) one
    /// over x > 0, both at z = 5. Returns u40's words 78 and 87 (3 * (x + 8 * y)) afterwards;
    /// they start as 0x0005_4000 (the half 2.0, and 5 in bits 16-26).
    fn run(dw3: u32, mask_b: u32) -> (u32, u32) {
        let host = crate::metal::test_host().expect("a Metal device");
        let kernel = kernel(host).expect("the kernel");
        let mut mem_a = (
            vec![0u8; 65536],
            vec![0u8; 65536],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut mem_b = (
            vec![0u8; 65536],
            vec![0u8; 65536],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let scene_a = square(host, &mut mem_a, 0.0, 4.0, 0x80);
        let scene_b = square(host, &mut mem_b, -4.0, 0.0, mask_b);
        let f = |x: f32| x.to_bits();
        // G-buffer word: bits 31 and 27 set, 29 clear; both 12-bit halves 0x800.
        let t330 = tex(host, MTLPixelFormat::R32Uint, &0x8880_0800u32.to_le_bytes());
        let t331 = tex(host, MTLPixelFormat::R32Float, &1.0f32.to_le_bytes());
        let t405 = buf(host, 16, &[(0, 2 << 27)]);
        let t408 = buf(host, 16, &[(0, 2 | 3 << 16), (4, 5 | 3 << 16)]);
        let u40 = buf(
            host,
            4 * 192,
            &[(4 * 78, 0x0005_4000), (4 * 87, 0x0005_4000)],
        );
        // b17: row 0 and row 3 begin with the same number (no random offset); row 0's is the pitch 8.
        let b17 = buf(host, 560, &[(0, f(8.0)), (0x30, f(8.0))]);
        let b20 = buf(host, 656, &[]);
        let t16 = buf(
            host,
            288,
            &[
                (0x10, f(1.0)),
                (0x20, f(1.0)),
                (0x30, f(1.0)),
                (0x4c, f(0.125)),
                (0x50, f(0.125)),
            ],
        );
        let t10 = buf(host, 340, &[(0x118, f(-1.0))]);
        let bound = Bound {
            scene_a: Some(&scene_a),
            scene_b: Some(&scene_b),
            buffers: [&t405, &t408, &u40, &b17, &b20, &t16, &t10],
            u40_bytes: 4 * 192,
            textures: [&t330, &t331],
            // dw1 = 1: "covered" is "on screen", which b20's zero matrix never is; t-max 100.
            constants: [0, 1, 100, dw3],
        };
        let cmd = host.queue.commandBuffer().unwrap();
        let encoder = cmd.computeCommandEncoder().unwrap();
        assert!(encode(&encoder, kernel, &bound));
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
        // SAFETY: inside the buffer.
        let word = |i: usize| unsafe {
            u40.0
                .contents()
                .as_ptr()
                .cast::<u32>()
                .add(i)
                .read_unaligned()
        };
        let out = (word(78), word(87));
        for m in [&mem_a, &mem_b] {
            rt_accel::mapping_replaced(m.1.as_ptr() as usize, 64);
            rt_accel::mapping_replaced(m.0.as_ptr() as usize, 64);
        }
        out
    }

    #[test]
    fn rt_reflection_shadows_path_b_asks_the_one_structure() {
        if crate::metal::test_host().is_none() {
            return;
        }
        // Root constant 3 is 0: loop 2 only, over t355: the point under its square (x < 0) is
        // marked, the other is not, whatever t354 holds over it.
        assert_eq!(run(0, 0x40), (0x0005_c000, 0x0005_4000));
        // The instance's mask without bit 6: loop 2 does not enter it.
        assert_eq!(run(0, 0x80), (0x0005_4000, 0x0005_4000));
    }

    #[test]
    fn rt_reflection_shadows_path_a_asks_the_first_then_the_second() {
        if crate::metal::test_host().is_none() {
            return;
        }
        // Root constant 3 is not 0: loop 1 over t354 stops the ray under its square (x > 0);
        // the other point, missed there and not covered, is asked again over t355 (loop 3).
        assert_eq!(run(1, 0x40), (0x0005_c000, 0x0005_c000));
        assert_eq!(run(1, 0x80), (0x0005_4000, 0x0005_c000));
    }
}
