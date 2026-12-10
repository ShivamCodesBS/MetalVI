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

use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResource, MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState,
    MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use super::Host;
use super::Shared;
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

/// Lightweight HDR color & motion-vector sanitizer run right before `MTLFXTemporalScaler`.
///
/// Prevents NaN, ±Inf, negative values, or FP16-overflow fireflies (e.g. from unclamped RT
/// resolve or volumetric/specular shaders) from exploding `MTLFXTemporalScaler`'s temporal
/// history into giant white/black blocky streaks, and zeroes engine sentinel motion vectors
/// (e.g. RAGE's `±10000.0` cutscene letterbox MVs).
const SANITIZE_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct SanitizeParams {
    uint2 size;
    float2 mv_scale;
};

inline bool valid_hdr(float3 rgb) {
    // ONLY NaN and +/-Inf are corrupt! Finite negative wide-gamut / denoised channels
    // (e.g. dark wet mud/water with R = -0.001, G = 0.08, B = 0.05) MUST NOT fail this
    // check — they are simply clamped per-channel to [0.0, 65000.0] below so the surface
    // never turns black.
    return all(isfinite(rgb));
}

kernel void metalfx_sanitize_color(
    constant SanitizeParams &P [[buffer(0)]],
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= P.size.x || id.y >= P.size.y) return;
    float4 c = src.read(id);
    if (!valid_hdr(c.rgb)) {
        // Distinguish +Inf (ultra-bright sun/flash FP16 overflow) from NaN / -Inf.
        const bool any_pos_inf = any(isinf(c.rgb) && (c.rgb > float3(0.0)));
        float3 sum = float3(0.0);
        float w = 0.0;
        const int2 p = int2(id);
        const int2 lim = int2(P.size) - 1;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int2 q = clamp(p + int2(dx, dy), int2(0), lim);
                float3 n = src.read(uint2(q)).rgb;
                if (valid_hdr(n)) {
                    sum += clamp(n, float3(0.0), float3(65000.0));
                    w += 1.0;
                }
            }
        }
        if (w > 0.0) {
            c.rgb = sum / w;
        } else if (any_pos_inf) {
            // Center of an ultra-bright sun disc where all neighbors also hit +Inf:
            // clamp to max finite FP16 instead of turning the sun black.
            c.rgb = float3(65000.0);
        } else {
            c.rgb = float3(0.0);
        }
    } else {
        c.rgb = clamp(c.rgb, float3(0.0), float3(65000.0));
    }
    c.a = isfinite(c.a) ? clamp(c.a, 0.0, 1.0) : 1.0;
    dst.write(c, id);
}

kernel void metalfx_sanitize_mv(
    constant SanitizeParams &P [[buffer(0)]],
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= P.size.x || id.y >= P.size.y) return;
    float2 m = src.read(id).xy;
    float2 scaled = m * P.mv_scale;
    const float sentinel_lim = 0.75 * float(max(P.size.x, P.size.y));
    if (!all(isfinite(scaled)) || length(scaled) > sentinel_lim) {
        dst.write(float4(0.0), id);
    } else {
        dst.write(float4(m, 0.0, 0.0), id);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct SanitizeParams {
    size: [u32; 2],
    mv_scale: [f32; 2],
}

struct SanitizePipelines {
    color: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}
// SAFETY: Metal compute pipeline states are immutable and thread-safe.
unsafe impl Send for SanitizePipelines {}
unsafe impl Sync for SanitizePipelines {}

fn sanitize_pipelines(host: &Host) -> Option<&'static SanitizePipelines> {
    static PIPES: OnceLock<Option<SanitizePipelines>> = OnceLock::new();
    PIPES
        .get_or_init(|| {
            let lib = host
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(SANITIZE_SHADER), None)
                .ok()?;
            let make = |name: &str| {
                let f = lib.newFunctionWithName(&NSString::from_str(name))?;
                host.device.newComputePipelineStateWithFunction_error(&f).ok()
            };
            Some(SanitizePipelines {
                color: make("metalfx_sanitize_color")?,
                mv: make("metalfx_sanitize_mv")?,
            })
        })
        .as_ref()
}

fn ensure_scratch(
    slot: &mut Option<Texture>,
    host: &Host,
    fmt: MTLPixelFormat,
    w: usize,
    h: usize,
    label: &str,
) -> Option<Texture> {
    if let Some(t) = slot.as_ref()
        && t.0.pixelFormat() == fmt
        && t.0.width() == w
        && t.0.height() == h
    {
        return Some(t.clone());
    }
    // SAFETY: valid 2D dimensions and format.
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(fmt, w, h, false)
    };
    desc.setStorageMode(MTLStorageMode::Private);
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    let raw = host.device.newTextureWithDescriptor(&desc)?;
    raw.setLabel(Some(&NSString::from_str(label)));
    let tex = Shared(raw);
    *slot = Some(tex.clone());
    Some(tex)
}

fn encode_sanitize(
    host: &Host,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    pipe: &ProtocolObject<dyn MTLComputePipelineState>,
    src: &Texture,
    dst: &Texture,
    w: usize,
    h: usize,
    mv_scale: [f32; 2],
    label: &str,
) {
    let Some(enc) = commands.computeCommandEncoder() else { return };
    enc.setLabel(Some(&NSString::from_str(label)));
    enc.setComputePipelineState(pipe);
    let params = SanitizeParams { size: [w as u32, h as u32], mv_scale };
    // SAFETY: POD `SanitizeParams` copied inline via `setBytes`; live texture bindings.
    unsafe {
        enc.setBytes_length_atIndex(
            NonNull::new((&params as *const SanitizeParams).cast_mut().cast()).unwrap(),
            std::mem::size_of::<SanitizeParams>(),
            0,
        );
        enc.setTexture_atIndex(Some(&*src.0), 0);
        enc.setTexture_atIndex(Some(&*dst.0), 1);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: w.div_ceil(8).max(1), height: h.div_ceil(8).max(1), depth: 1 },
        MTLSize { width: 8, height: 8, depth: 1 },
    );
    enc.endEncoding();
    let _ = host;
}

struct Scaler {
    key: Key,
    temporal: bool,
    object: Retained<AnyObject>,
    clean_color: Option<Texture>,
    clean_motion: Option<Texture>,
}
// SAFETY: a MetalFX scaler is used from one encoding thread at a time (the lock below).
unsafe impl Send for Scaler {}

static SCALER: Mutex<Option<Scaler>> = Mutex::new(None);

/// MetalFX from `color` (and `depth`, `motion` for the temporal scaler)
/// into `output`, in `commands` (no encoder open). False if nothing was encoded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upscale(host: &Host, commands: &ProtocolObject<dyn MTLCommandBuffer>, up: &Upscale, color: &Texture, depth: Option<&Texture>, motion: Option<&Texture>, output: &Texture, frame: u32) -> bool {
    let t = |h: &Texture| (h.0.pixelFormat(), h.0.width(), h.0.height());
    let (cw, ch) = (color.0.width(), color.0.height());
    let content = (if up.render[0] == 0 { cw } else { (up.render[0] as usize).min(cw) }, if up.render[1] == 0 { ch } else { (up.render[1] as usize).min(ch) });
    let key = Key { color: t(color), depth: depth.map(|d| d.0.pixelFormat()), motion: motion.map(|m| m.0.pixelFormat()), output: t(output), content, auto_exposure: up.exposure == 0 && up.context_flags & (1 << 5) != 0 };
    let mut scaler = SCALER.lock().unwrap_or_else(|e| e.into_inner());
    if scaler.as_ref().is_none_or(|s| s.key != key) {
        let temporal = (depth.is_some() && motion.is_some()).then(|| make_temporal(host, &key)).flatten();
        let made = match temporal {
            Some(object) => Some(Scaler { key, temporal: true, object, clean_color: None, clean_motion: None }),
            None => make_spatial(host, &key).map(|object| Scaler { key, temporal: false, object, clean_color: None, clean_motion: None }),
        };
        tracing::warn!(frame, ?key, temporal = made.as_ref().map(|s| s.temporal), depth = ?depth.map(t), motion = ?motion.map(t), jitter = ?up.jitter, motion_scale = ?up.motion_scale, render = ?up.render, upscale = ?up.upscale, pre_exposure = up.pre_exposure, context_flags = format_args!("{:#x}", up.context_flags), "XH_GPU_UPSCALER=metalfx: a MetalFX scaler for the title's upscale (temporal: Some(true); spatial fallback: Some(false); none: None)");
        *scaler = made;
    }
    let Some(s) = scaler.as_mut() else { return false };
    let (jitter, motion_scale) = parameters(up);

    // Sanitize HDR color (NaN/Inf/FP16-overflow fireflies) and motion vectors (engine +/-10000
    // letterbox sentinels) before feeding `MTLFXTemporalScaler`.
    let pipes = sanitize_pipelines(host);
    let fed_color = if let (Some(pipes), Some(dst)) = (
        pipes,
        ensure_scratch(&mut s.clean_color, host, color.0.pixelFormat(), cw, ch, "xh_metalfx_clean_color"),
    ) {
        encode_sanitize(
            host,
            commands,
            &pipes.color,
            color,
            &dst,
            cw,
            ch,
            [1.0, 1.0],
            "XH_GPU_UPSCALER: sanitize HDR color",
        );
        dst
    } else {
        color.clone()
    };
    let fed_motion = if s.temporal
        && let Some(m) = motion
    {
        let (mw, mh) = (m.0.width(), m.0.height());
        if let (Some(pipes), Some(dst)) = (
            pipes,
            ensure_scratch(&mut s.clean_motion, host, m.0.pixelFormat(), mw, mh, "xh_metalfx_clean_motion"),
        ) {
            encode_sanitize(
                host,
                commands,
                &pipes.mv,
                m,
                &dst,
                mw,
                mh,
                motion_scale,
                "XH_GPU_UPSCALER: sanitize motion vectors",
            );
            Some(dst)
        } else {
            Some(m.clone())
        }
    } else {
        motion.cloned()
    };

    let object = &*s.object;
    // SAFETY: a scaler made for these formats and sizes; live textures; no encoder open.
    unsafe {
        let _: () = msg_send![object, setColorTexture: &*fed_color.0];
        let _: () = msg_send![object, setOutputTexture: &*output.0];
        let _: () = msg_send![object, setInputContentWidth: content.0];
        let _: () = msg_send![object, setInputContentHeight: content.1];
        if s.temporal {
            let (Some(depth), Some(motion)) = (depth, fed_motion.as_ref()) else { return false };
            let _: () = msg_send![object, setDepthTexture: &*depth.0];
            let _: () = msg_send![object, setMotionTexture: &*motion.0];
            let _: () = msg_send![object, setJitterOffsetX: jitter[0]];
            let _: () = msg_send![object, setJitterOffsetY: jitter[1]];
            let _: () = msg_send![object, setMotionVectorScaleX: motion_scale[0]];
            let _: () = msg_send![object, setMotionVectorScaleY: motion_scale[1]];
            let _: () = msg_send![object, setReset: Bool::new(up.reset)];
            let _: () = msg_send![object, setDepthReversed: Bool::new(up.context_flags & (1 << 3) != 0)];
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

    #[test]
    fn metalfx_sanitize_eliminates_nan_inf_and_sentinel_mv() {
        use objc2_metal::{MTLOrigin, MTLRegion, MTLResourceOptions};
        let Some(host) = crate::metal::test_host() else { return };
        let pipes = sanitize_pipelines(host).expect("metalfx sanitize pipelines must compile");
        let (w, h) = (16usize, 16usize);
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } };
        let make_shared = |fmt: MTLPixelFormat| -> Texture {
            let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(fmt, w, h, false) };
            d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            d.setStorageMode(MTLStorageMode::Shared);
            Shared(host.device.newTextureWithDescriptor(&d).unwrap())
        };

        // Inject NaN, +Inf, -Inf, negative, a bright finite sun disc (20000.0), and an
        // all-+Inf 3x3 sun core (must stay bright 65000.0, NEVER turn black!).
        let src_c = make_shared(MTLPixelFormat::RGBA32Float);
        let dst_c = make_shared(MTLPixelFormat::RGBA32Float);
        let mut cdata = vec![0.5f32; w * h * 4];
        for &(x, y, val) in &[
            (4, 4, f32::NAN),
            (5, 5, f32::INFINITY),
            (6, 6, f32::NEG_INFINITY),
            (7, 7, -10.0),
            (8, 8, 20000.0),
        ] {
            let o = (y * w + x) * 4;
            cdata[o] = val;
            cdata[o + 1] = val;
            cdata[o + 2] = val;
        }
        for sy in 11..=13 {
            for sx in 11..=13 {
                let o = (sy * w + sx) * 4;
                cdata[o] = f32::INFINITY;
                cdata[o + 1] = f32::INFINITY;
                cdata[o + 2] = f32::INFINITY;
            }
        }
        // Inject a 3x3 wet-mud patch where R is slightly negative (-0.01) while G/B are
        // valid (0.15, 0.08): must preserve G/B and clamp R->0, NEVER wipe the patch black!
        for my in 0..=2 {
            for mx in 0..=2 {
                let o = (my * w + mx) * 4;
                cdata[o] = -0.01;
                cdata[o + 1] = 0.15;
                cdata[o + 2] = 0.08;
            }
        }
        unsafe {
            src_c.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                NonNull::new(cdata.as_ptr().cast_mut().cast()).unwrap(),
                w * 16,
            );
        }

        // Inject RAGE +/-10000 sentinel MVs alongside a valid (2.0, -1.0) MV.
        let src_mv = make_shared(MTLPixelFormat::RG32Float);
        let dst_mv = make_shared(MTLPixelFormat::RG32Float);
        let mut mdata = vec![0.0f32; w * h * 2];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 2;
                if y == 0 || y == h - 1 {
                    mdata[o] = -10000.0;
                    mdata[o + 1] = -10000.0;
                } else {
                    mdata[o] = 2.0;
                    mdata[o + 1] = -1.0;
                }
            }
        }
        unsafe {
            src_mv.0.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                NonNull::new(mdata.as_ptr().cast_mut().cast()).unwrap(),
                w * 8,
            );
        }

        let cmd = host.queue.commandBuffer().unwrap();
        encode_sanitize(host, &cmd, &pipes.color, &src_c, &dst_c, w, h, [1.0, 1.0], "test_color");
        encode_sanitize(host, &cmd, &pipes.mv, &src_mv, &dst_mv, w, h, [1.0, 1.0], "test_mv");
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);

        let mut out_c = vec![0.0f32; w * h * 4];
        unsafe {
            dst_c.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out_c.as_mut_ptr().cast()).unwrap(),
                w * 16,
                region,
                0,
            );
        }
        for i in (0..out_c.len()).step_by(4) {
            for ch in 0..3 {
                assert!(
                    out_c[i + ch].is_finite() && out_c[i + ch] >= 0.0 && out_c[i + ch] <= 65000.0,
                    "sanitized HDR color must be finite and in [0, 65000], got {}",
                    out_c[i + ch]
                );
            }
        }
        // NaN pixel must be reconstructed from 0.5 neighbors.
        let o_nan = (4 * w + 4) * 4;
        assert!((out_c[o_nan] - 0.5).abs() < 0.05, "NaN pixel reconstructed as {}", out_c[o_nan]);
        // Finite bright sun (20000.0) must stay bright, never darkened.
        let o_sun = (8 * w + 8) * 4;
        assert!((out_c[o_sun] - 20000.0).abs() < 1.0, "finite sun pixel must be preserved, got {}", out_c[o_sun]);
        // All-+Inf sun core center (12, 12) must clamp to 65000.0, NEVER turn black!
        let o_inf_core = (12 * w + 12) * 4;
        assert!(out_c[o_inf_core] >= 60000.0, "all-+Inf sun core must stay bright, got {}", out_c[o_inf_core]);
        // Wet-mud patch center (1, 1) with slightly negative R must keep G=0.15, B=0.08 (NEVER black!).
        let o_mud = (1 * w + 1) * 4;
        assert_eq!(out_c[o_mud], 0.0);
        assert!((out_c[o_mud + 1] - 0.15).abs() < 0.01, "mud G lost: {}", out_c[o_mud + 1]);
        assert!((out_c[o_mud + 2] - 0.08).abs() < 0.01, "mud B lost: {}", out_c[o_mud + 2]);

        let mut out_mv = vec![0.0f32; w * h * 2];
        unsafe {
            dst_mv.0.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out_mv.as_mut_ptr().cast()).unwrap(),
                w * 8,
                region,
                0,
            );
        }
        // Sentinel top/bottom rows zeroed; valid interior row preserved.
        assert_eq!((out_mv[0], out_mv[1]), (0.0, 0.0));
        let o_mid = (8 * w + 8) * 2;
        assert_eq!((out_mv[o_mid], out_mv[o_mid + 1]), (2.0, -1.0));
        let _ = MTLResourceOptions::StorageModeShared;
    }
}
