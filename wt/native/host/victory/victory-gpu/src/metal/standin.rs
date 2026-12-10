//! Stand-ins of the backend's own for title compute programs that cannot
//! be translated for this GPU.
//!
//! `CS_AlphTransmissionPrefilterMip` (thread groups of 256 that share memory
//! across two console waves: no 32-lane form) makes the half-size copies of
//! the scene that glass shows blurred behind it (the transmission chain:
//! prefilter, Gaussian blur along x and y, denoise, history). Without it the
//! chain ran on zeros and every pane showed its own haze and nothing behind
//! it (run v6: the cell's window, opaque yellow). Here: each texture the
//! program was to write gets the texture it reads, scaled down with a box
//! filter (the largest first, each next one from the one before).
//!
//! shortcut: a box filter, not the program's own weights; the title blurs
//! the result along both axes right after.

use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLSize, MTLTexture};

use super::{Host, Shared, Texture};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void xh_downsample(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dst.get_width() || at.y >= dst.get_height()) return;
    constexpr sampler linear(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 size = float2(dst.get_width(), dst.get_height());
    float2 uv = (float2(at) + 0.5) / size;
    // Four taps a quarter of a destination texel off the centre: a box over
    // the texel for sources up to four times its size.
    float2 q = 0.25 / size;
    float4 c = src.sample(linear, uv + float2(-q.x, -q.y), level(0))
             + src.sample(linear, uv + float2( q.x, -q.y), level(0))
             + src.sample(linear, uv + float2(-q.x,  q.y), level(0))
             + src.sample(linear, uv + float2( q.x,  q.y), level(0));
    dst.write(c * 0.25, at);
}
kernel void xh_clear_1d(texture1d_array<float, access::write> dst [[texture(0)]], constant float4& value [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dst.get_width() || at.y >= dst.get_array_size()) return;
    dst.write(value, at.x, at.y);
}
kernel void xh_zero(texture2d<float, access::write> dst [[texture(0)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dst.get_width() || at.y >= dst.get_height()) return;
    dst.write(float4(0.0), at);
}
kernel void xh_sanitize_far_depth(texture2d<float, access::read_write> dst [[texture(0)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dst.get_width() || at.y >= dst.get_height()) return;
    float4 v = dst.read(at);
    if (!isfinite(v.x)) {
        dst.write(float4(10000.0, v.y, v.z, v.w), at);
    }
}
"#;

/// `XH_GPU_ZERO_OUTPUTS=<hash>,...`: an experiment: the float textures these
/// compute programs write are cleared to zero right after each of their
/// dispatches (the depth pyramid's programs: nothing is culled as hidden
/// then).
pub(crate) fn zeroed(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| std::env::var("XH_GPU_ZERO_OUTPUTS").unwrap_or_default().split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect()).iter().any(|h| h == hash)
}

/// Clears the 2D float textures among `written`.
pub(crate) fn zero(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, written: &[Texture]) {
    static KERNEL: OnceLock<Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = host.device.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).ok()?;
        let function = library.newFunctionWithName(&NSString::from_str("xh_zero"))?;
        host.device.newComputePipelineStateWithFunction_error(&function).ok().map(Shared)
    });
    let Some(kernel) = kernel else { return };
    let Some(encoder) = commands.computeCommandEncoder() else { return };
    encoder.setComputePipelineState(&kernel.0);
    for t in written.iter().filter(|t| t.0.textureType() == objc2_metal::MTLTextureType::Type2D && matches!(t.0.pixelFormat(), objc2_metal::MTLPixelFormat::R32Float | objc2_metal::MTLPixelFormat::R16Float)) {
        // SAFETY: a live 2D texture the program just wrote.
        unsafe { encoder.setTexture_atIndex(Some(&t.0), 0) };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: t.0.width().div_ceil(8), height: t.0.height().div_ceil(8), depth: 1 },
            MTLSize { width: 8, height: 8, depth: 1 },
        );
    }
    encoder.endEncoding();
}

/// `XH_GPU_SANITIZE_FAR_DEPTH` (default `1`; `0`/`off` disables): sanitizes
/// non-finite (`NaN`/`±Inf`) sentinels written by
/// `CS_DownsampleFarDistanceTargetDepth` (`4e65e4280be47b4b`) and
/// `CS_GenerateRayCoords` (`022eb4531da1421b`) into a finite far distance
/// (`10000.0` m), preserving all finite depths. Prevents `NaN` propagation into
/// `PS_BreakableGlassNoCrack` / `CS_AlphTransmissionPrefilterMip` (which
/// otherwise turns dynamic glass panes such as doors and terrariums into black
/// 8x8/16x16 blocks).
pub(crate) fn sanitize_far_depth_wanted(hash: &str) -> bool {
    if hash != "4e65e4280be47b4b" && hash != "022eb4531da1421b" {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XH_GPU_SANITIZE_FAR_DEPTH")
            .map_or(true, |v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("off"))
    })
}

/// Replaces non-finite (`NaN`/`±Inf`) texels in 2D `R32Float`/`R16Float` UAV
/// textures among `written` with `10000.0`, leaving all finite values intact.
pub(crate) fn sanitize_far_depth(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, written: &[Texture]) {
    static KERNEL: OnceLock<Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = host.device.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).ok()?;
        let function = library.newFunctionWithName(&NSString::from_str("xh_sanitize_far_depth"))?;
        host.device.newComputePipelineStateWithFunction_error(&function).ok().map(Shared)
    });
    let Some(kernel) = kernel else { return };
    let targets: Vec<&Texture> = written
        .iter()
        .filter(|t| {
            t.0.textureType() == objc2_metal::MTLTextureType::Type2D
                && matches!(t.0.pixelFormat(), objc2_metal::MTLPixelFormat::R32Float | objc2_metal::MTLPixelFormat::R16Float)
                && t.0.usage().contains(objc2_metal::MTLTextureUsage::ShaderRead)
                && t.0.usage().contains(objc2_metal::MTLTextureUsage::ShaderWrite)
        })
        .collect();
    if targets.is_empty() {
        return;
    }
    let Some(encoder) = commands.computeCommandEncoder() else { return };
    encoder.setLabel(Some(&NSString::from_str("stand-in: sanitize far depth NaN")));
    encoder.setComputePipelineState(&kernel.0);
    for t in targets {
        // SAFETY: live 2D R32Float/R16Float read-write texture the program just wrote.
        unsafe { encoder.setTexture_atIndex(Some(&t.0), 0) };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: t.0.width().div_ceil(8), height: t.0.height().div_ceil(8), depth: 1 },
            MTLSize { width: 8, height: 8, depth: 1 },
        );
    }
    encoder.endEncoding();
}

/// Pixel programs (`PS_RemapDepth_*`) that attempt to remap the main depth
/// buffer in-place (`DepthWrite=true, DepthFunc=ALWAYS`, 0 color targets)
/// during first-person / in-car phone rendering, reading a `1x1` zeroed SRV
/// on Metal and overwriting the entire `Depth32Float_Stencil8` scene depth
/// with `0.0` (which causes `CS_DepthProcessingHBO` to classify every pixel
/// as sky and blacks out the phone screen). Controlled by
/// `XH_GPU_SKIP_REMAP_DEPTH` (default on; set `0` to disable).
pub(crate) fn skip_remap_depth(hash: &str) -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        std::env::var("XH_GPU_SKIP_REMAP_DEPTH").map(|v| v.trim() != "0").unwrap_or(true)
    });
    on && matches!(hash, "f3860f1588999479")
}

/// `XH_GPU_STANDIN=0`: no stand-ins (the programs are skipped, as before).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_STANDIN").map_or(true, |v| v != "0"))
}

/// Whether `container` (a title compute program without a host side) has a
/// stand-in here: by its name, which the container carries.
pub(crate) fn wanted(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_AlphTransmissionPrefilterMip";
    on() && container.windows(NAME.len()).any(|w| w == NAME)
}

fn kernel(host: &Host) -> Option<&'static Shared<ProtocolObject<dyn MTLComputePipelineState>>> {
    static KERNEL: OnceLock<Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            let library: Retained<ProtocolObject<dyn MTLLibrary>> = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
                .inspect_err(|e| tracing::error!(error = %e.localizedDescription(), "the stand-in kernels do not compile"))
                .ok()?;
            let function = library.newFunctionWithName(&NSString::from_str("xh_downsample"))?;
            host.device.newComputePipelineStateWithFunction_error(&function).ok().map(Shared)
        })
        .as_ref()
}

/// Writes `from`, scaled down, into each of `to` (largest first; each next
/// one from the one before). False if nothing could be encoded.
pub(crate) fn downsample(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, from: &Texture, to: &[Texture]) -> bool {
    let Some(kernel) = kernel(host) else { return false };
    let Some(encoder) = commands.computeCommandEncoder() else { return false };
    encoder.setLabel(Some(&NSString::from_str("stand-in: transmission prefilter")));
    encoder.setComputePipelineState(&kernel.0);
    let mut source = from;
    for target in to {
        // SAFETY: live textures, a 2D one read and a 2D one written.
        unsafe {
            encoder.setTexture_atIndex(Some(&source.0), 0);
            encoder.setTexture_atIndex(Some(&target.0), 1);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: target.0.width().div_ceil(8), height: target.0.height().div_ceil(8), depth: 1 },
            MTLSize { width: 8, height: 8, depth: 1 },
        );
        source = target;
    }
    encoder.endEncoding();
    true
}

/// A clear of a one-dimensional texture (Metal renders into none): a kernel
/// writes `value` to every texel of `view` (a float format; seen as an
/// array of one for a plain 1D view). False if nothing was encoded.
pub(crate) fn clear_1d(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, view: &ProtocolObject<dyn MTLTexture>, value: [f32; 4]) -> bool {
    static KERNEL: OnceLock<Option<Shared<ProtocolObject<dyn MTLComputePipelineState>>>> = OnceLock::new();
    let Some(kernel) = KERNEL.get_or_init(|| {
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = host.device.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).ok()?;
        let function = library.newFunctionWithName(&NSString::from_str("xh_clear_1d"))?;
        host.device.newComputePipelineStateWithFunction_error(&function).ok().map(Shared)
    }) else {
        return false;
    };
    // (As a 1D array: a view of a plain 1D texture of that type.)
    let array = match view.textureType() {
        objc2_metal::MTLTextureType::Type1DArray => Some(objc2::rc::Retained::from(view)),
        // SAFETY: a 1D texture viewed as an array of its one slice, same format.
        objc2_metal::MTLTextureType::Type1D => unsafe {
            view.newTextureViewWithPixelFormat_textureType_levels_slices(view.pixelFormat(), objc2_metal::MTLTextureType::Type1DArray, objc2_foundation::NSRange { location: 0, length: 1 }, objc2_foundation::NSRange { location: 0, length: 1 })
        },
        _ => None,
    };
    let Some(array) = array else { return false };
    let Some(encoder) = commands.computeCommandEncoder() else { return false };
    encoder.setLabel(Some(&NSString::from_str("host: clear of a 1D texture")));
    encoder.setComputePipelineState(&kernel.0);
    // SAFETY: a live texture and 16 bytes copied at this call.
    unsafe {
        encoder.setTexture_atIndex(Some(&array), 0);
        encoder.setBytes_length_atIndex(std::ptr::NonNull::from(&value).cast(), 16, 0);
    }
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: array.width().div_ceil(64), height: array.arrayLength(), depth: 1 },
        MTLSize { width: 64, height: 1, depth: 1 },
    );
    encoder.endEncoding();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_1d_texture_is_cleared_by_the_kernel() {
        use objc2_metal::{MTLBlitCommandEncoder, MTLCommandQueue, MTLPixelFormat, MTLResourceOptions, MTLStorageMode, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage, MTLOrigin, MTLBuffer};
        let Some(host) = crate::metal::test_host() else { return };
        // (The library of all the stand-ins compiles, the new kernel with it.)
        assert!(host.device.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).is_ok());
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type1D);
        d.setPixelFormat(MTLPixelFormat::R32Float);
        // SAFETY: a positive width.
        unsafe { d.setWidth(4096) };
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        d.setStorageMode(MTLStorageMode::Private);
        let t = host.device.newTextureWithDescriptor(&d).unwrap();
        let commands = host.queue.commandBuffer().unwrap();
        assert!(clear_1d(host, &commands, &t, [-0.5, 0.0, 0.0, 0.0]));
        let out = host.device.newBufferWithLength_options(4096 * 4, MTLResourceOptions::StorageModeShared).unwrap();
        let blit = commands.blitCommandEncoder().unwrap();
        // SAFETY: the whole 1D texture into a buffer of its size.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(&t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: 4096, height: 1, depth: 1 }, &out, 0, 4096 * 4, 4096 * 4);
        }
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        // SAFETY: a shared buffer the finished command buffer wrote.
        let v = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<f32>(), 4096) };
        assert!(v.iter().all(|&x| x == -0.5));
    }

    #[test]
    fn sanitize_far_depth_replaces_nan_preserves_finite() {
        use std::ptr::NonNull;
        use objc2_metal::{MTLCommandQueue, MTLOrigin, MTLPixelFormat, MTLRegion, MTLStorageMode, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage};
        let Some(host) = crate::metal::test_host() else { return };
        let desc = MTLTextureDescriptor::new();
        desc.setTextureType(MTLTextureType::Type2D);
        desc.setPixelFormat(MTLPixelFormat::R32Float);
        // SAFETY: positive texture dimensions.
        unsafe {
            desc.setWidth(4);
            desc.setHeight(2);
        }
        desc.setStorageMode(MTLStorageMode::Shared);
        desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let tex = host.device.newTextureWithDescriptor(&desc).expect("R32Float texture");
        let input: [f32; 8] = [1.287, f32::NAN, 380.7815, f32::INFINITY, 0.0, f32::NEG_INFINITY, 12.5, f32::NAN];
        // SAFETY: 8 f32s = 32 bytes matching 4x2 R32Float region.
        unsafe {
            tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 4, height: 2, depth: 1 } },
                0,
                NonNull::new(input.as_ptr() as *mut _).unwrap(),
                16,
            );
        }
        let commands = host.queue.commandBuffer().unwrap();
        sanitize_far_depth(host, &commands, &[Shared(tex.clone())]);
        commands.commit();
        commands.waitUntilCompleted();
        let mut out = [0.0f32; 8];
        // SAFETY: reading 4x2 R32Float region into 8 f32s.
        unsafe {
            tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr() as *mut _).unwrap(),
                16,
                MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 4, height: 2, depth: 1 } },
                0,
            );
        }
        assert_eq!(out, [1.287, 10000.0, 380.7815, 10000.0, 0.0, 10000.0, 12.5, 10000.0]);
    }
}

#[cfg(test)]
mod dispatch_cost {
    //! A measurement, not a check: what one compute dispatch costs the GPU
    //! by itself on this Mac, in a serial pass (as the host encodes the
    //! title's dispatches) and in a concurrent one, for the attribution of
    //! the frame's compute time (`cargo test … dispatch_cost -- --nocapture`).
    use super::*;
    use objc2_metal::{MTLCommandQueue, MTLComputePassDescriptor, MTLDispatchType, MTLResourceOptions};

    const KERNEL: &str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i & 63] += 1; }\n";

    fn time(host: &Host, dispatches: usize, kind: MTLDispatchType, groups: usize) -> f64 {
        let library = host.device.newLibraryWithSource_options_error(&NSString::from_str(KERNEL), None).unwrap();
        let function = library.newFunctionWithName(&NSString::from_str("k")).unwrap();
        let pipeline = host.device.newComputePipelineStateWithFunction_error(&function).unwrap();
        let out = host.device.newBufferWithLength_options(4096, MTLResourceOptions::StorageModePrivate).unwrap();
        let commands = host.queue.commandBuffer().unwrap();
        let pass = MTLComputePassDescriptor::new();
        pass.setDispatchType(kind);
        let encoder = commands.computeCommandEncoderWithDescriptor(&pass).unwrap();
        encoder.setComputePipelineState(&pipeline);
        // SAFETY: a live buffer at index 0.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&out), 0, 0) };
        for _ in 0..dispatches {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: groups, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
        }
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        (commands.GPUEndTime() - commands.GPUStartTime()) * 1e3
    }

    #[test]
    fn one_dispatch_costs_this_much_on_this_gpu() {
        let Some(host) = crate::metal::test_host() else { return };
        let _ = time(host, 100, MTLDispatchType::Serial, 1);
        for groups in [1usize, 16] {
            let serial = time(host, 3000, MTLDispatchType::Serial, groups);
            let concurrent = time(host, 3000, MTLDispatchType::Concurrent, groups);
            println!("3000 dispatches of {groups} group(s) of 64: serial {serial:.2} ms ({:.2} us each), concurrent {concurrent:.2} ms ({:.2} us each)", serial * 1e3 / 3000.0, concurrent * 1e3 / 3000.0);
        }
    }

    #[test]
    fn skip_remap_depth_matches_known_hash() {
        assert!(skip_remap_depth("f3860f1588999479"));
        assert!(!skip_remap_depth("0000000000000000"));
    }
}
