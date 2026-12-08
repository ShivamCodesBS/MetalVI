//! `XH_GPU_UPSCALER=metalfx`: Apple's MetalFX in the place of the title's
//! upscaler (FSR 4). The title's `ffxDispatch` of an upscale is taken at the
//! API (`ffx.rs`) and recorded into its command list; on replay
//! [`upscale`] encodes a MetalFX temporal scaler from the colour, depth and
//! motion vectors it names into its output, with its jitter and
//! motion-vector scale ([`parameters`]); a spatial scaler (colour in,
//! colour out) where the temporal one cannot be made for these formats.
//! The title's own passes after it (tone mapping, composite, dither) then
//! read an upscaled scene instead of the zeros they read with the chain
//! skipped (run ve2) or the hang they met with it run (run wc1).

use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType,
    MTLRegion, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};

use super::Host;
use super::record::Upscale;
use super::Texture;

#[link(name = "MetalFX", kind = "framework")]
unsafe extern "C" {}

/// `XH_GPU_UPSCALER=metalfx` (default `off`: the title's chain runs, or the
/// lit view leaves it out, as before; `native`: see [`native`]; also enabled automatically when
/// `XH_GPU_FRAMEGEN=metalfx` is set unless `XH_GPU_UPSCALER` is explicitly set).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test)
            && match std::env::var("XH_GPU_UPSCALER") {
                Ok(v) => v.trim() == "metalfx",
                Err(_) => super::framegen::on(),
            }
    })
}

/// `XH_GPU_UPSCALER=native`: no upscaler at all. The title renders at its
/// output's size (`XH_TITLE_RENDER_SCALE` is taken as 1, `xenora_host::patch`),
/// is given no jitter (`ffx.rs`), and its upscale dispatch becomes a plain
/// copy of its colour into its output ([`copy`]): no MetalFX, no FSR, no
/// temporal gathering of frames.
pub(crate) fn native() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !cfg!(test) && xenora_host::patch::native_output())
}

/// The shaders of [`copy`], written by hand for it.
const COPY_SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
    float2 uv;
};

// One triangle over the target: uv runs 0..1 across it, top-left first.
vertex Corner xh_native_vertex(uint id [[vertex_id]]) {
    float2 p = float2((id << 1) & 2, id & 2);
    Corner out;
    out.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = float2(p.x, 1.0 - p.y);
    return out;
}

// The colour's texels as they are (at equal sizes each pixel reads its own
// texel's centre; at other sizes the nearest four, weighted).
fragment float4 xh_native_copy(Corner in [[stage_in]], texture2d<float> color [[texture(0)]], sampler s [[sampler(0)]]) {
    return color.sample(s, in.uv);
}
"#;

struct Copier {
    format: MTLPixelFormat,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}
// SAFETY: pipeline and sampler states are immutable and free-threaded.
unsafe impl Send for Copier {}

static COPIER: Mutex<Option<Copier>> = Mutex::new(None);

fn copier(host: &Host, format: MTLPixelFormat) -> Option<Copier> {
    let library = host
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(COPY_SHADERS), None)
        .map_err(|e| tracing::error!(error = %e.localizedDescription(), "XH_GPU_UPSCALER=native: the copy's shaders do not compile"))
        .ok()?;
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(library.newFunctionWithName(&NSString::from_str("xh_native_vertex")).as_deref());
    descriptor.setFragmentFunction(library.newFunctionWithName(&NSString::from_str("xh_native_copy")).as_deref());
    // SAFETY: attachment 0 exists.
    unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(format);
    let pipeline = host
        .device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .map_err(|e| tracing::error!(?format, error = %e.localizedDescription(), "XH_GPU_UPSCALER=native: no pipeline for the copy into the output's format"))
        .ok()?;
    let sampler = MTLSamplerDescriptor::new();
    sampler.setMinFilter(MTLSamplerMinMagFilter::Linear);
    sampler.setMagFilter(MTLSamplerMinMagFilter::Linear);
    Some(Copier { format, pipeline, sampler: host.device.newSamplerStateWithDescriptor(&sampler)? })
}

/// `XH_GPU_UPSCALER=native`: `color` copied into `output` by one pass that
/// draws a triangle over it, in `commands` (no encoder open). Where the
/// output cannot be drawn into, a MetalFX spatial scaler at the same sizes
/// stands in (said once). False if nothing was encoded.
pub(crate) fn copy(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, up: &Upscale, color: &Texture, output: &Texture, frame: u32) -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    let size = |t: &Texture| (t.0.pixelFormat(), t.0.width(), t.0.height());
    let drawable = output.0.usage().contains(MTLTextureUsage::RenderTarget);
    SAID.call_once(|| {
        tracing::warn!(frame, color = ?size(color), output = ?size(output), render = ?up.render, upscale = ?up.upscale, jitter = ?up.jitter, plain_copy = drawable, "XH_GPU_UPSCALER=native: no upscaler; the title's colour is copied into its upscale output as it is (plain_copy=false: the output cannot be drawn into, so a MetalFX spatial scaler at equal sizes stands in)");
    });
    if !drawable {
        return upscale(host, commands, up, color, None, None, output, frame);
    }
    let format = output.0.pixelFormat();
    let mut held = COPIER.lock().unwrap_or_else(|e| e.into_inner());
    if held.as_ref().is_none_or(|c| c.format != format) {
        *held = copier(host, format);
    }
    let Some(c) = held.as_ref() else { return false };
    let pass = MTLRenderPassDescriptor::new();
    // SAFETY: attachment 0 exists.
    let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setTexture(Some(&output.0));
    attachment.setLoadAction(MTLLoadAction::DontCare);
    attachment.setStoreAction(MTLStoreAction::Store);
    let Some(encoder) = commands.renderCommandEncoderWithDescriptor(&pass) else { return false };
    encoder.setRenderPipelineState(&c.pipeline);
    // SAFETY: a live texture and sampler at the slots the shader names; three vertices made from their ids.
    unsafe {
        encoder.setFragmentTexture_atIndex(Some(&color.0), 0);
        encoder.setFragmentSamplerState_atIndex(Some(&c.sampler), 0);
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    encoder.endEncoding();
    true
}

/// MetalFX's jitter offset and motion-vector scale from FSR's.
///
/// FSR (`ffx_upscale.h`): `pixelSpaceMV = motionVector * motionVectorScale`,
/// render pixels, from the current frame's pixel to where it was in the
/// previous one; the jitter is the sub-pixel offset applied to the
/// projection, in render pixels. MetalFX (`MTLFXTemporalScaler`): the motion
/// texture times `motionVectorScaleX/Y` is render pixels, the same
/// direction (current to previous); `jitterOffsetX/Y` the same offset in
/// render pixels. So both carry over as they are. shortcut: the signs are
/// taken as equal (both APIs' documentation puts the y axis down in pixel
/// space); `XH_GPU_METALFX_JITTER=<sx>,<sy>` multiplies the jitter (e.g.
/// `1,-1`) if a run shows the picture swimming.
pub(crate) fn parameters(up: &Upscale) -> ([f32; 2], [f32; 2]) {
    static SIGN: OnceLock<[f32; 2]> = OnceLock::new();
    let sign = *SIGN.get_or_init(|| {
        let raw = std::env::var("XH_GPU_METALFX_JITTER").unwrap_or_default();
        let mut s = [1.0, 1.0];
        for (to, v) in s.iter_mut().zip(raw.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        s
    });
    let scale = [if up.motion_scale[0] == 0.0 { 1.0 } else { up.motion_scale[0] }, if up.motion_scale[1] == 0.0 { 1.0 } else { up.motion_scale[1] }];
    ([up.jitter[0] * sign[0], up.jitter[1] * sign[1]], scale)
}

/// What a scaler is made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    color: (MTLPixelFormat, usize, usize),
    depth: Option<MTLPixelFormat>,
    motion: Option<MTLPixelFormat>,
    output: (MTLPixelFormat, usize, usize),
    content: (usize, usize),
    auto_exposure: bool,
}

struct Scaler {
    key: Key,
    temporal: bool,
    object: Retained<AnyObject>,
}
// SAFETY: a MetalFX scaler is used from one encoding thread at a time (the lock below).
unsafe impl Send for Scaler {}

static SCALER: Mutex<Option<Scaler>> = Mutex::new(None);

/// `XH_GPU_METALFX_AUTO_EXPOSURE=1` (off by default): MetalFX temporal
/// auto-exposure blacks out or corrupts frames whenever the HDR color buffer
/// contains a `+Inf` texel; default to an explicit 1×1 `R16Float` exposure
/// texture filled with `1.0` (`0x3C00`) unless opted in.
fn auto_exposure_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XH_GPU_METALFX_AUTO_EXPOSURE").is_ok_and(|v| v.trim() == "1"))
}

/// Shared 1×1 `R16Float` texture containing `1.0` (`0x3C00`) for MetalFX
/// temporal exposure when auto-exposure is disabled.
fn exposure_one(host: &Host) -> Option<&'static Texture> {
    static TEX: OnceLock<Option<Texture>> = OnceLock::new();
    TEX.get_or_init(|| {
        // SAFETY: valid 1×1 2D R16Float descriptor and 2-byte upload region.
        unsafe {
            let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R16Float,
                1,
                1,
                false,
            );
            d.setStorageMode(MTLStorageMode::Shared);
            d.setUsage(MTLTextureUsage::ShaderRead);
            let t = host.device.newTextureWithDescriptor(&d)?;
            let one: u16 = 0x3C00; // 1.0 in IEEE-754 binary16
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize { width: 1, height: 1, depth: 1 },
            };
            t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                std::ptr::NonNull::from(&one).cast(),
                2,
            );
            Some(super::Shared(t))
        }
    })
    .as_ref()
}

/// MetalFX from `color` (and `depth`, `motion` for the temporal scaler)
/// into `output`, in `commands` (no encoder open). False if nothing was encoded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upscale(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, up: &Upscale, color: &Texture, depth: Option<&Texture>, motion: Option<&Texture>, output: &Texture, frame: u32) -> bool {
    let t = |h: &Texture| (h.0.pixelFormat(), h.0.width(), h.0.height());
    let (cw, ch) = (color.0.width(), color.0.height());
    let content = (if up.render[0] == 0 { cw } else { (up.render[0] as usize).min(cw) }, if up.render[1] == 0 { ch } else { (up.render[1] as usize).min(ch) });
    let auto_exposure = auto_exposure_enabled() && up.exposure == 0 && up.context_flags & (1 << 5) != 0;
    let key = Key { color: t(color), depth: depth.map(|d| d.0.pixelFormat()), motion: motion.map(|m| m.0.pixelFormat()), output: t(output), content, auto_exposure };
    let mut scaler = SCALER.lock().unwrap_or_else(|e| e.into_inner());
    if scaler.as_ref().is_none_or(|s| s.key != key) {
        let temporal = (depth.is_some() && motion.is_some()).then(|| make_temporal(host, &key)).flatten();
        let made = match temporal {
            Some(object) => Some(Scaler { key, temporal: true, object }),
            None => make_spatial(host, &key).map(|object| Scaler { key, temporal: false, object }),
        };
        tracing::warn!(frame, ?key, temporal = made.as_ref().map(|s| s.temporal), depth = ?depth.map(t), motion = ?motion.map(t), jitter = ?up.jitter, motion_scale = ?up.motion_scale, render = ?up.render, upscale = ?up.upscale, pre_exposure = up.pre_exposure, context_flags = format_args!("{:#x}", up.context_flags), "XH_GPU_UPSCALER=metalfx: a MetalFX scaler for the title's upscale (temporal: Some(true); spatial fallback: Some(false); none: None)");
        *scaler = made;
    }
    let Some(s) = scaler.as_ref() else { return false };
    let object = &*s.object;
    let (jitter, motion_scale) = parameters(up);
    // SAFETY: a scaler made for these formats and sizes; live textures; no encoder open.
    unsafe {
        let _: () = msg_send![object, setColorTexture: &*color.0];
        let _: () = msg_send![object, setOutputTexture: &*output.0];
        let _: () = msg_send![object, setInputContentWidth: content.0];
        let _: () = msg_send![object, setInputContentHeight: content.1];
        if s.temporal {
            let (Some(depth), Some(motion)) = (depth, motion) else { return false };
            let _: () = msg_send![object, setDepthTexture: &*depth.0];
            let _: () = msg_send![object, setMotionTexture: &*motion.0];
            let _: () = msg_send![object, setJitterOffsetX: jitter[0]];
            let _: () = msg_send![object, setJitterOffsetY: jitter[1]];
            let _: () = msg_send![object, setMotionVectorScaleX: motion_scale[0]];
            let _: () = msg_send![object, setMotionVectorScaleY: motion_scale[1]];
            let _: () = msg_send![object, setReset: Bool::new(up.reset)];
            let _: () = msg_send![object, setDepthReversed: Bool::new(up.context_flags & (1 << 3) != 0)];
            if !s.key.auto_exposure
                && let Some(exp) = exposure_one(host)
            {
                let _: () = msg_send![object, setExposureTexture: &*exp.0];
            }
            if up.pre_exposure > 0.0 {
                let _: () = msg_send![object, setPreExposure: up.pre_exposure];
            }
        }
        let _: () = msg_send![object, encodeToCommandBuffer: commands];
    }
    true
}

fn make_temporal(host: &Host, key: &Key) -> Option<Retained<AnyObject>> {
    // SAFETY: MetalFX's documented class and selectors; a live device.
    unsafe {
        let device: &ProtocolObject<dyn objc2_metal::MTLDevice> = &host.device;
        let supported: bool = msg_send![class!(MTLFXTemporalScalerDescriptor), supportsDevice: device];
        if !supported {
            return None;
        }
        let d: Retained<AnyObject> = msg_send![class!(MTLFXTemporalScalerDescriptor), new];
        let _: () = msg_send![&*d, setInputWidth: key.color.1];
        let _: () = msg_send![&*d, setInputHeight: key.color.2];
        let _: () = msg_send![&*d, setOutputWidth: key.output.1];
        let _: () = msg_send![&*d, setOutputHeight: key.output.2];
        let _: () = msg_send![&*d, setColorTextureFormat: key.color.0];
        let _: () = msg_send![&*d, setDepthTextureFormat: key.depth?];
        let _: () = msg_send![&*d, setMotionTextureFormat: key.motion?];
        let _: () = msg_send![&*d, setOutputTextureFormat: key.output.0];
        let _: () = msg_send![&*d, setAutoExposureEnabled: Bool::new(key.auto_exposure)];
        if key.content != (key.color.1, key.color.2) {
            // (Dynamic resolution: the content may be smaller than the input texture.)
            let _: () = msg_send![&*d, setInputContentPropertiesEnabled: Bool::YES];
            let _: () = msg_send![&*d, setInputContentMinScale: key.output.1 as f32 / key.color.1 as f32];
            let _: () = msg_send![&*d, setInputContentMaxScale: 3.0f32];
        }
        msg_send![&*d, newTemporalScalerWithDevice: device]
    }
}

fn make_spatial(host: &Host, key: &Key) -> Option<Retained<AnyObject>> {
    // SAFETY: as above.
    unsafe {
        let device: &ProtocolObject<dyn objc2_metal::MTLDevice> = &host.device;
        let supported: bool = msg_send![class!(MTLFXSpatialScalerDescriptor), supportsDevice: device];
        if !supported {
            return None;
        }
        let d: Retained<AnyObject> = msg_send![class!(MTLFXSpatialScalerDescriptor), new];
        let _: () = msg_send![&*d, setInputWidth: key.color.1];
        let _: () = msg_send![&*d, setInputHeight: key.color.2];
        let _: () = msg_send![&*d, setOutputWidth: key.output.1];
        let _: () = msg_send![&*d, setOutputHeight: key.output.2];
        let _: () = msg_send![&*d, setColorTextureFormat: key.color.0];
        let _: () = msg_send![&*d, setOutputTextureFormat: key.output.0];
        // (MTLFXSpatialScalerColorProcessingModeHDR: linear HDR before the title's tone mapping.)
        let _: () = msg_send![&*d, setColorProcessingMode: 2isize];
        msg_send![&*d, newSpatialScalerWithDevice: device]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandQueue, MTLDevice, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage};

    fn texture(host: &Host, format: MTLPixelFormat, w: usize, h: usize) -> Texture {
        // SAFETY: a plain 2D texture.
        let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(format, w, h, false) };
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget);
        d.setStorageMode(MTLStorageMode::Private);
        super::super::Shared(host.device.newTextureWithDescriptor(&d).unwrap())
    }

    fn run(host: &Host, up: &Upscale, depth: Option<&Texture>, motion: Option<&Texture>) -> bool {
        let (color, output) = (texture(host, MTLPixelFormat::RGBA16Float, 64, 36), texture(host, MTLPixelFormat::RGBA16Float, 128, 72));
        let commands = host.queue.commandBuffer().unwrap();
        let made = upscale(host, &commands, up, &color, depth, motion, &output, 0);
        commands.commit();
        commands.waitUntilCompleted();
        assert_eq!(commands.status(), objc2_metal::MTLCommandBufferStatus::Completed);
        made
    }

    #[test]
    fn the_temporal_and_spatial_scalers_run_on_this_gpu() {
        let Some(host) = crate::metal::test_host() else { return };
        let up = Upscale { jitter: [0.25, -0.25], motion_scale: [64.0, 36.0], render: [64, 36], upscale: [128, 72], pre_exposure: 1.0, reset: true, context_flags: 1 << 3, ..Default::default() };
        let depth = texture(host, MTLPixelFormat::Depth32Float, 64, 36);
        let motion = texture(host, MTLPixelFormat::RG16Float, 64, 36);
        assert!(run(host, &up, Some(&depth), Some(&motion)), "no temporal scaler");
        assert!(SCALER.lock().unwrap().as_ref().is_some_and(|s| s.temporal), "the temporal one, given depth and motion");
        assert!(run(host, &up, None, None), "no spatial scaler");
        assert!(SCALER.lock().unwrap().as_ref().is_some_and(|s| !s.temporal));
    }

    /// The native copy puts the colour's texels into an output of another
    /// format unchanged.
    #[test]
    fn the_native_copy_keeps_the_texels() {
        use objc2_metal::{MTLBlitCommandEncoder, MTLOrigin, MTLRegion, MTLSize};
        let Some(host) = crate::metal::test_host() else { return };
        let (w, h) = (8usize, 4usize);
        let shared = |format| {
            // SAFETY: a plain 2D texture.
            let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(format, w, h, false) };
            d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
            d.setStorageMode(MTLStorageMode::Shared);
            super::super::Shared(host.device.newTextureWithDescriptor(&d).unwrap())
        };
        let (color, output) = (shared(MTLPixelFormat::RGBA32Float), shared(MTLPixelFormat::RGBA16Float));
        let texels: Vec<f32> = (0..w * h).flat_map(|i| [i as f32 * 0.25, 1.0 + i as f32, 0.5, 1.0]).collect();
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } };
        // SAFETY: w*h texels of 16 bytes for the whole of level 0.
        unsafe { color.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, std::ptr::NonNull::new(texels.as_ptr().cast_mut().cast()).unwrap(), w * 16) };
        let commands = host.queue.commandBuffer().unwrap();
        let up = Upscale { render: [w as u32, h as u32], upscale: [w as u32, h as u32], ..Default::default() };
        assert!(copy(host, &commands, &up, &color, &output, 0));
        let blit = commands.blitCommandEncoder().unwrap();
        blit.synchronizeResource(output.0.as_ref());
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        assert_eq!(commands.status(), objc2_metal::MTLCommandBufferStatus::Completed);
        let mut read = vec![0u16; w * h * 4];
        // SAFETY: w*h texels of 8 bytes of level 0 into the buffer.
        unsafe { output.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::new(read.as_mut_ptr().cast()).unwrap(), w * 8, region, 0) };
        // (Half floats of 0.25 steps and small integers are exact: 5.0 is 0x4500, 1.25 is 0x3D00.)
        assert_eq!(&read[4 * 5..4 * 5 + 4], &[0x3D00, 0x4600, 0x3800, 0x3C00], "texel 5: 1.25, 6.0, 0.5, 1.0");
        assert_eq!(&read[..4], &[0x0000, 0x3C00, 0x3800, 0x3C00], "texel 0: 0.0, 1.0, 0.5, 1.0");
    }

    #[test]
    fn jitter_and_motion_scale_carry_over_from_fsr() {
        // UV-space motion vectors (FSR: scale = render size) stay so; pixel
        // ones (scale 1, or 0 unset) are 1; the jitter is the same pixels.
        let up = Upscale { jitter: [0.3, -0.2], motion_scale: [1280.0, 720.0], ..Default::default() };
        assert_eq!(parameters(&up), ([0.3, -0.2], [1280.0, 720.0]));
        let up = Upscale { jitter: [0.0, 0.5], motion_scale: [0.0, 0.0], ..Default::default() };
        assert_eq!(parameters(&up), ([0.0, 0.5], [1.0, 1.0]));
    }
}
